"""Kaggle: train the L-series model (2xT4) from the prepared corpus.

Paste THE WHOLE FILE over a cell in a GPU (T4 x2) notebook, attach:
  - the Chinese corpus (notebook output pre-training-meterial-generation
    and/or the dataset saved from the prep run -- both are auto-found),
  - the code (+ zh tail) dataset saved from the prep run,
  - the FineWeb-Edu shards dataset (namanchanana/fineweb, read directly),
turn Internet=On, select GPU T4 x2 in Settings, and run the cell.

MODE:
  "plan"   -- print discovered chunk dirs / token totals / resume candidate, then exit
  "bench"  -- ~20 min smoke leg into l02b-v1-bench (verify tok/s, VRAM, grad_norm)
  "formal" -- fresh training leg into l02b-v1-run (explicit --resume never)
  "resume" -- continue from the newest checkpoint_last.pt found in
              /kaggle/working/l02b-v1-run or any attached input dataset

Chunk dirs are de-duplicated by segment name and ordered deterministically
(zh: wiki segments then ocsg segments, each by segment number; code: by
language, then segment number), so the stream order -- and therefore the
step-derived resume cursor -- is identical on every leg as long as the same
segments are attached.  New segments must only ever appear with higher
numbers (appended at the end of their group), never inserted in the middle.

Each leg ends by itself after TRAIN_MAX_MINUTES (the clock starts when this
cell launches torchrun; deduct whatever session time you already spent on
attaching/downloading before setting it).  After a leg, Save Version the
notebook output as a NEW dataset (e.g. l02b-v1-ckpt-leg1) -- never as a new
version of a corpus dataset -- then attach it next session with
MODE="resume" and the same corpus mounts.  The repo clone lives in /tmp, so
/kaggle/working contains only the run dir (checkpoint + log) and the saved
dataset stays clean.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ================= CONFIG (edit these) =================
MODE = "bench"                    # "plan" | "bench" | "formal" | "resume"
TRAIN_MAX_MINUTES = 600           # formal/resume leg length (leave buffer before the 12h session cap)
BENCH_MAX_MINUTES = 20
GPUS_PER_NODE = 2
MICRO_BATCH = 4
GRAD_ACCUM = 4
SEQ_LEN = 2048
LR = 3e-4
SDPA_BACKEND = "auto"             # T4 has no FlashAttention; try "efficient" vs "math" in bench if tok/s looks low
EN_DIR_OVERRIDE = ""              # e.g. "/kaggle/input/datasets/namanchanana/fineweb"
# ======================================================

SCRIPT_VERSION = "2027-01-01-train-r1"
REPO_URL = "https://github.com/tryoooooofff/EEA-api.git"
REPO_BRANCH = "arena/242d2736-eea-api"
ZH_TARGET_TOKENS = 9_900_000_000
CODE_TARGET_TOKENS = 1_800_000_000
CODE_LANGUAGE_ORDER = ["Python", "Java", "JavaScript", "C++", "Go", "Rust", "C"]
RUN_OUT_NAME = "l02b-v1-run"
BENCH_OUT_NAME = "l02b-v1-bench"
INPUT_ROOT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
WORKING_ROOT = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
SCRATCH_ROOT = Path(os.environ.get("KAGGLE_SCRATCH_DIR", "/tmp"))  # not saved to output
REPO_CLONE_DEST = SCRATCH_ROOT / "EEA-api"


def log(*a):
    print("[train-only]", *a, flush=True)


# ---------------- repo bootstrap (fresh clone in /tmp, output stays clean) ----------------

def _is_repo(p):
    p = Path(p)
    return (p / "l_series" / "train.py").exists() and (p / "l_series" / "data.py").exists()


def ensure_repo():
    env_dir = os.environ.get("EEA_API_DIR")
    if env_dir and _is_repo(env_dir):
        log(f"repo override EEA_API_DIR={env_dir}")
        return Path(env_dir)
    dest = REPO_CLONE_DEST
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.name != "EEA-api":
            raise SystemExit(f"refusing to remove unexpected scratch path {dest}; set EEA_API_DIR")
        shutil.rmtree(dest, ignore_errors=True)
    last_err = None
    for attempt in (1, 2):
        log(f"cloning {REPO_URL} (branch {REPO_BRANCH}) -> {dest} (attempt {attempt}) ...")
        r = subprocess.run(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, str(dest)])
        if r.returncode == 0 and _is_repo(dest):
            log(f"repo ready at {dest}")
            return dest
        last_err = r.returncode
        shutil.rmtree(dest, ignore_errors=True)
    raise SystemExit(f"git clone failed (rc={last_err}); cannot proceed without the repo code")


def cleanup_working_strays():
    """Remove legacy repo clones/caches from /kaggle/working so the saved
    checkpoint dataset contains only the run dir."""
    removed = []
    for name in ("EEA-api", "hf-cache"):
        p = WORKING_ROOT / name
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            removed.append(name)
    for p in sorted(WORKING_ROOT.rglob("__pycache__"), key=lambda x: -len(str(x))):
        shutil.rmtree(p, ignore_errors=True)
    if removed:
        log(f"cleaned working strays: {removed}")


# ---------------- corpus discovery ----------------

def _under_any(path, dirs):
    for d in dirs:
        try:
            path.relative_to(d)
            return True
        except ValueError:
            continue
    return False


def scan_chunks(roots):
    """Find prepared chunk dirs under roots, de-duplicated by segment dir
    name (later roots win; within a root, later sorted paths win)."""
    best = {}
    dups = 0
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for mf in sorted(root.rglob("manifest.json")):
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if data.get("kind") != "l_series_corpus_chunk":
                continue
            if not any(mf.parent.glob("*.bin")):
                continue
            if mf.parent.name in best and best[mf.parent.name]["dir"] != mf.parent:
                dups += 1
            best[mf.parent.name] = {"dir": mf.parent, "manifest": data}
    if dups:
        log(f"note: {dups} duplicate segment dir(s) found under multiple mounts; counted once")
    return list(best.values())


def source_key(manifest):
    stream = manifest.get("stream")
    src = manifest.get("source") or {}
    if stream == "en":
        return "en_tokenized"
    if stream == "zh" and src.get("type") == "local":
        return "zh_wiki"
    if stream == "zh":
        return "zh_ocsg"
    if stream == "code":
        return f"code:{src.get('config') or 'local'}"
    return f"{stream}:unknown"


def _manifest_tokens(m):
    total = m.get("tokens_written_total_in_dir")
    if total is None:
        total = sum(int(s.get("tokens", 0)) for s in m.get("shards", []))
    return int(total)


def summarize(chunks):
    totals = {"zh": 0, "en": 0, "code": 0}
    per_source = {}
    for c in chunks:
        m = c["manifest"]
        key = source_key(m)
        per_source[key] = per_source.get(key, 0) + _manifest_tokens(m)
        if m.get("stream") in totals:
            totals[m["stream"]] += _manifest_tokens(m)
    return totals, per_source


def _segment_index(name):
    m = re.search(r"-(\d+)$", name)
    return int(m.group(1)) if m else 0


def ordered_chunk_dirs(chunks):
    """Deterministic stream order (stable across legs/mounts):
    zh = wiki segments, then ocsg segments (each by segment number);
    code = by language (fixed order), then segment number."""
    def zh_group(c):
        k = source_key(c["manifest"])
        return {"zh_wiki": 0, "zh_ocsg": 1}.get(k, 2)

    zh = sorted([c for c in chunks if c["manifest"].get("stream") == "zh"],
                key=lambda c: (zh_group(c), _segment_index(c["dir"].name), c["dir"].name))
    lang_rank = {lang: i for i, lang in enumerate(CODE_LANGUAGE_ORDER)}
    code = sorted(
        [c for c in chunks if c["manifest"].get("stream") == "code"],
        key=lambda c: (lang_rank.get((c["manifest"].get("source") or {}).get("config"), 99),
                       str((c["manifest"].get("source") or {}).get("config") or ""),
                       _segment_index(c["dir"].name), c["dir"].name))
    en_prep = sorted([c for c in chunks if c["manifest"].get("stream") == "en"],
                     key=lambda c: (_segment_index(c["dir"].name), c["dir"].name))
    return {"zh": [c["dir"] for c in zh],
            "code": [c["dir"] for c in code],
            "en_prepared": [c["dir"] for c in en_prep]}


def discover_en_dirs(input_root, chunk_dirs):
    """FineWeb-Edu dir: the non-chunk parent holding the most .bin/.npy
    bytes under the input root (the ~19.9 GB namanchanana/fineweb mount)."""
    if EN_DIR_OVERRIDE:
        return [Path(EN_DIR_OVERRIDE)]
    by_parent = {}
    for pattern in ("*.npy", "*.bin"):
        for f in Path(input_root).rglob(pattern):
            if _under_any(f.parent, chunk_dirs):
                continue
            by_parent[f.parent] = by_parent.get(f.parent, 0) + f.stat().st_size
    if not by_parent:
        return []
    return [max(by_parent, key=by_parent.get)]


def find_resume_checkpoint():
    """Newest formal checkpoint: same-session working run dir first-class,
    plus any checkpoint_last.pt attached as input (chosen by saved step)."""
    candidates = []
    local = WORKING_ROOT / RUN_OUT_NAME / "checkpoint_last.pt"
    if local.exists():
        candidates.append(local)
    for p in Path(INPUT_ROOT).rglob("checkpoint_last.pt"):
        candidates.append(p)
    if not candidates:
        return None

    def rank(p):
        step = -1
        info = p.parent / "checkpoint_last.info.json"
        try:
            step = int(json.loads(info.read_text(encoding="utf-8")).get("step", -1))
        except Exception:
            pass
        try:
            mtime = p.stat().st_mtime
        except OSError:
            mtime = 0
        return (step, mtime)

    return max(candidates, key=rank)


# ---------------- training launch ----------------

def build_train_command(repo, mode, zh_dirs, en_dirs, code_dirs, resume_path):
    if mode == "bench":
        out_dir = WORKING_ROOT / BENCH_OUT_NAME
        max_minutes, save_min, save_steps, log_steps = BENCH_MAX_MINUTES, 5, 50, 10
        resume_arg = ["--resume", "never"]
    elif mode == "resume":
        if resume_path is None:
            raise SystemExit("MODE='resume' but no checkpoint found; attach the previous leg's "
                             "output dataset (it must contain checkpoint_last.pt).")
        out_dir = WORKING_ROOT / RUN_OUT_NAME
        max_minutes, save_min, save_steps, log_steps = TRAIN_MAX_MINUTES, 15, 500, 20
        resume_arg = ["--resume", str(resume_path)]
    else:  # formal
        out_dir = WORKING_ROOT / RUN_OUT_NAME
        max_minutes, save_min, save_steps, log_steps = TRAIN_MAX_MINUTES, 15, 500, 20
        resume_arg = ["--resume", "never"]  # explicit: never silently auto-resume a stale checkpoint
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={GPUS_PER_NODE}",
           str(Path(repo) / "l_series" / "train.py")]
    for d in zh_dirs:
        cmd += ["--zh-dir", str(d)]
    for d in en_dirs:
        cmd += ["--en-dir", str(d)]
    for d in code_dirs:
        cmd += ["--code-dir", str(d)]
    cmd += ["--out-dir", str(out_dir), "--seq-len", str(SEQ_LEN),
            "--micro-batch", str(MICRO_BATCH), "--grad-accum", str(GRAD_ACCUM),
            "--lr", str(LR), "--min-lr", "3e-5", "--warmup-steps", "200", "--schedule", "wsd",
            "--save-every-minutes", str(save_min), "--save-every-steps", str(save_steps),
            "--max-minutes", str(max_minutes), "--log-every-steps", str(log_steps),
            "--log-every-sec", "60", "--sdpa-backend", SDPA_BACKEND]
    cmd += resume_arg
    return cmd, out_dir


def check_gpus():
    try:
        import torch
    except Exception as e:
        if MODE == "plan":
            log(f"WARNING: torch not importable ({e!r}); plan mode only")
            return
        raise SystemExit(f"torch not importable ({e!r}); train in a Kaggle GPU notebook with torch preinstalled")
    n = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(n)]
    log(f"GPUs visible: {n} {names}")
    if MODE != "plan" and n < GPUS_PER_NODE:
        raise SystemExit(f"need {GPUS_PER_NODE} GPUs (Settings -> Accelerator -> GPU T4 x2); visible={n}. "
                         f"Do not start a formal leg on fewer GPUs (batch geometry is part of the resume cursor).")


def main():
    log(f"train-only {SCRIPT_VERSION} MODE={MODE} input={INPUT_ROOT} working={WORKING_ROOT}")
    if INPUT_ROOT.exists():
        log("input top-level: " + ", ".join(sorted(p.name for p in INPUT_ROOT.iterdir())))
    WORKING_ROOT.mkdir(parents=True, exist_ok=True)
    repo = ensure_repo()
    cleanup_working_strays()
    check_gpus()

    chunks = scan_chunks([INPUT_ROOT, WORKING_ROOT])
    ordered = ordered_chunk_dirs(chunks)
    chunk_dirs = [c["dir"] for c in chunks]
    en_dirs = ordered["en_prepared"] if ordered["en_prepared"] else discover_en_dirs(INPUT_ROOT, chunk_dirs)
    totals, per_source = summarize(chunks)
    log(f"zh chunk dirs ({len(ordered['zh'])}): {[d.name for d in ordered['zh']]}")
    log(f"code chunk dirs ({len(ordered['code'])}): {[d.name for d in ordered['code']]}")
    log(f"en dirs ({len(en_dirs)}): {en_dirs}")
    log(f"prepared tokens: zh={totals['zh']:,}/{ZH_TARGET_TOKENS:,} code={totals['code']:,}/{CODE_TARGET_TOKENS:,} "
        f"en_prepared={totals['en']:,}")
    for k in sorted(per_source):
        log(f"  {k}: {per_source[k]:,} tokens")
    resume_candidate = find_resume_checkpoint()
    log(f"resume checkpoint candidate: {resume_candidate}")

    if MODE == "plan":
        log("plan mode: nothing launched. "
            "First GPU leg: MODE='bench'; then MODE='formal'; later legs MODE='resume'.")
        return
    if MODE not in ("bench", "formal", "resume"):
        raise SystemExit(f"unknown MODE={MODE!r} (expected plan/bench/formal/resume)")

    if not ordered["zh"]:
        raise SystemExit("No zh chunk dirs found. Attach the Chinese corpus notebook output "
                         "(pre-training-meterial-generation) and/or the prep-run dataset under Input.")
    if not ordered["code"]:
        raise SystemExit("No code chunk dirs found. Attach the NEW dataset saved from the prep run "
                         "(it contains l-code-* dirs). The Chinese notebook output alone has no code.")
    if not en_dirs:
        raise SystemExit("No English shard dir found. Attach namanchanana/fineweb, or set EN_DIR_OVERRIDE.")
    if totals["zh"] < ZH_TARGET_TOKENS:
        log(f"WARNING: zh prepared {totals['zh']:,} < target {ZH_TARGET_TOKENS:,} "
            f"(missing {(ZH_TARGET_TOKENS - totals['zh']) / 1e6:.0f}M); proceeding with what is attached.")
    if totals["code"] < CODE_TARGET_TOKENS:
        log(f"WARNING: code prepared {totals['code']:,} < target {CODE_TARGET_TOKENS:,} "
            f"(missing {(CODE_TARGET_TOKENS - totals['code']) / 1e6:.0f}M); proceeding with what is attached. "
            f"Mixture weights still assume code is ~10% of tokens.")

    cmd, out_dir = build_train_command(repo, MODE, ordered["zh"], en_dirs, ordered["code"],
                                       resume_candidate if MODE == "resume" else None)
    env = dict(os.environ)
    env.setdefault("NCCL_P2P_DISABLE", "1")  # T4 PCIe hosts can hang on NCCL P2P at step 0
    env.setdefault("NCCL_IB_DISABLE", "1")
    log("CMD: " + " ".join(cmd))
    log(f"leg budget: {TRAIN_MAX_MINUTES if MODE != 'bench' else BENCH_MAX_MINUTES} min from torchrun start; "
        f"checkpoint -> {out_dir}")
    try:
        rc = subprocess.run(cmd, env=env).returncode
    except KeyboardInterrupt:
        log("interrupted. train.py saves a final checkpoint on SIGINT; if it did not get to run, "
            "the last periodic checkpoint is in the out dir. Save Version the output as a NEW dataset "
            "now, then next session attach it with MODE='resume'.")
        return
    info_path = out_dir / "checkpoint_last.info.json"
    if info_path.exists():
        log("checkpoint info: " + info_path.read_text(encoding="utf-8").replace("\n", " "))
    if WORKING_ROOT.exists():
        log("working top-level (saved dataset will contain only these): "
            + ", ".join(sorted(p.name for p in WORKING_ROOT.iterdir())))
    if rc != 0:
        log(f"ERROR: training exited rc={rc}. If checkpoint_last.info.json exists above, Save Version "
            f"the output as a NEW dataset NOW to keep that checkpoint, then resume next session.")
        return
    log(f"DONE mode={MODE}. Save Version NOW as a NEW dataset (e.g. l02b-v1-ckpt-leg1; "
        f"never a new version of a corpus dataset), then next leg: attach it, keep the SAME corpus "
        f"mounts, set MODE='resume'.")


if __name__ == "__main__":
    main()
