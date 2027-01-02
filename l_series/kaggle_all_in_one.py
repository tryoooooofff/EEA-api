"""Kaggle all-in-one entry point for L-series v1 -- paste THE WHOLE FILE
over the default template cell in a Kaggle notebook and run it.

How it works
------------
1. It finds (or git-clones) this repo, auto-discovers your mounted datasets
   under /kaggle/input (Chinese Wikipedia text dir, English token shards,
   and any previous `l-series-data-v1` output chunks), and reads every
   chunk's manifest.json to know exactly what has already been prepared.
2. MODE="prep" (CPU notebook): measures GPT-2 tokenizer efficiency on a
   real Chinese sample (STOPs before tokenizing anything if GPT-2 looks
   too wasteful for Chinese, unless FORCE_GPT2=True), then prepares the
   corpus in resumable segments (wiki -> OpenCSG Chinese -> Stack-Edu code)
   until this session's time budget is used up.  Segments land in
   /kaggle/working/l-*, so at the end of the session click SAVE VERSION
   (first time: create private dataset `l-series-data-v1`) and the next
   session -- same pasted code, previous output attached as input --
   automatically continues from the manifests.  Never delete or reorder
   existing chunk dirs; new segments are only ever appended.
3. MODE="bench"/"formal"/"resume" (GPU T4 x2 notebook): assembles the
   --zh-dir/--code-dir chunk list in a fixed order plus the English shard
   dir, then launches torchrun training.  "bench" is a ~20 min smoke leg,
   "formal" starts a fresh run, "resume" continues from the newest
   checkpoint_last.pt found in the inputs.  After the leg ends, Save
   Version the notebook output (dataset `l02b-v1-ckpt`) before closing
   the session, or the checkpoint is lost.

Set Internet=On in the notebook settings.  Only the CONFIG block below
(especially MODE and SESSION_BUDGET_MINUTES / TRAIN_MAX_MINUTES) needs
editing; everything else is discovered automatically.  For a dry look at
what would happen, set MODE="plan" first.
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
MODE = "prep"  # "plan" | "prep" | "bench" | "formal" | "resume"
SESSION_BUDGET_MINUTES = 600        # prep mode: stop launching new segments after this
FIRST_SEGMENT_TOKENS = 100_000_000  # first segment per source (then sized by measured rate)
SEGMENT_HOURS = 4.0                 # target duration of later segments
MIN_SEGMENT_TOKENS = 10_000_000
MAX_SEGMENT_TOKENS = 1_500_000_000
TOKENIZER_GATE_TOK_PER_HAN = 1.6    # prep mode: stop if GPT-2 looks this wasteful on Chinese
FORCE_GPT2 = False                  # True = ignore the tokenizer gate
TRAIN_MAX_MINUTES = 630             # formal/resume legs (leave 30-45 min before session cap)
BENCH_MAX_MINUTES = 20
GPUS_PER_NODE = 2
MICRO_BATCH = 4
GRAD_ACCUM = 4
SEQ_LEN = 2048
LR = 3e-4
SDPA_BACKEND = "auto"
WIKI_DIR_OVERRIDE = ""              # e.g. "/kaggle/input/my-wiki-dataset" (auto-discovered if empty)
EN_DIR_OVERRIDE = ""                # e.g. "/kaggle/input/my-fineweb-shards" (auto-discovered if empty)
# ======================================================

REPO_URL = "https://github.com/tryoooooofff/EEA-api.git"
REPO_BRANCH = "arena/242d2736-eea-api"
ZH_TARGET_TOKENS = 9_900_000_000
CODE_TARGET_TOKENS = 1_800_000_000
ZH_HF_REPO = "opencsg/chinese-fineweb-edu"
CODE_HF_REPO = "HuggingFaceTB/stack-edu"
CODE_LANGUAGE_TARGETS = {
    "Python": 600_000_000, "Java": 300_000_000, "JavaScript": 250_000_000,
    "C++": 200_000_000, "Go": 150_000_000, "Rust": 150_000_000, "C": 150_000_000,
}
INPUT_ROOT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
WORKING_ROOT = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def log(*a):
    print("[all-in-one]", *a, flush=True)


# ---------------- repo bootstrap ----------------

def _is_repo(p):
    p = Path(p)
    return (p / "l_series" / "prepare_data.py").exists() and (p / "l_series" / "train.py").exists()


def ensure_repo():
    candidates = []
    env_dir = os.environ.get("EEA_API_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    f = globals().get("__file__")
    if f:
        try:
            sp = Path(f).resolve()
            candidates += [sp.parent, sp.parent.parent, sp.parent / "EEA-api"]
        except Exception:
            pass
    candidates += [Path.cwd(), Path("/tmp") / "EEA-api", WORKING_ROOT / "EEA-api", WORKING_ROOT]
    for c in candidates:
        if _is_repo(c):
            log(f"repo found at {c}")
            return c
    dest = Path("/tmp") / "EEA-api"  # scratch: keeps /kaggle/working (and saved outputs) clean
    WORKING_ROOT.mkdir(parents=True, exist_ok=True)
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} exists but is not an EEA-api clone; remove it or set EEA_API_DIR")
    log(f"cloning {REPO_URL} (branch {REPO_BRANCH}) -> {dest} ...")
    subprocess.run(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, str(dest)], check=True)
    if not _is_repo(dest):
        raise SystemExit(f"clone finished but l_series/ not found in {dest}")
    return dest


# ---------------- discovery ----------------

def _under_any(path, dirs):
    for d in dirs:
        try:
            path.relative_to(d)
            return True
        except ValueError:
            continue
    return False


def scan_chunks(roots):
    """Find prepare_data.py output chunks (manifest.json + .bin shards)."""
    chunks = []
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
            chunks.append({"dir": mf.parent, "manifest": data})
    chunks.sort(key=lambda c: (str(c["manifest"].get("finished_at", "")), str(c["dir"])))
    return chunks


def source_key(manifest):
    stream = manifest.get("stream")
    src = manifest.get("source") or {}
    if stream == "zh" and src.get("type") == "local":
        return "zh_wiki"
    if stream == "zh":
        return "zh_ocsg"
    if stream == "code":
        return f"code:{src.get('config') or 'local'}"
    if stream == "en":
        return "en_tokenized"
    return f"{stream}:unknown"


def summarize_chunks(chunks):
    state = {"zh_tokens": 0, "code_tokens": 0, "en_tokens": 0, "per_source": {}, "segment_count": len(chunks)}
    for c in chunks:
        m = c["manifest"]
        key = source_key(m)
        total = m.get("tokens_written_total_in_dir")
        if total is None:
            total = sum(s.get("tokens", 0) for s in m.get("shards", []))
        per = state["per_source"].setdefault(
            key, {"tokens": 0, "docs_seen_total": 0, "exhausted": False, "segments": 0})
        per["tokens"] += int(total)
        per["segments"] += 1
        if int(m.get("docs_seen_total", 0)) >= per["docs_seen_total"]:
            per["docs_seen_total"] = int(m.get("docs_seen_total", 0))
            per["exhausted"] = (m.get("stop_reason") == "source_exhausted")
        if m.get("stream") == "zh":
            state["zh_tokens"] += int(total)
        elif m.get("stream") == "code":
            state["code_tokens"] += int(total)
        elif m.get("stream") == "en":
            state["en_tokens"] += int(total)
    return state


def _is_wiki_text_file(path):
    # Formats prepare_data.py can read as local text; case-insensitive.
    # NOTE: plain ".txt" must be included -- some Kaggle wiki uploads are
    # uncompressed .txt, and missing them makes discovery return None.
    name = path.name.lower()
    return name.endswith(".txt.gz") or name.endswith(".txt") or name.endswith(".jsonl") or name.endswith(".parquet")


def describe_input_tree(input_root, max_depth=3, max_lines=150):
    root = Path(input_root)
    if not root.exists():
        return f"{root} does not exist"
    lines = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        rel = Path(dirpath).relative_to(root)
        depth = 0 if str(rel) == "." else len(rel.parts)
        if depth >= max_depth:
            dirnames[:] = []  # do not descend further
        lines.append(f"{'  ' * depth}{Path(dirpath).name}/  ({len(filenames)} files)")
        for fn in filenames[:10]:
            try:
                sz = (Path(dirpath) / fn).stat().st_size
            except OSError:
                sz = -1
            lines.append(f"{'  ' * depth}  {fn}  {sz:,} bytes")
        if len(filenames) > 10:
            lines.append(f"{'  ' * depth}  ... (+{len(filenames) - 10} more files)")
        if len(lines) >= max_lines:
            lines.append("... (tree truncated)")
            break
    return "\n".join(lines) if lines else "(empty)"


def _top_dir(input_root, rel_parts, parent):
    # Kaggle now mounts under /kaggle/input/datasets/<owner>/<slug>/...
    # (and notebooks/models similarly).  Group by that dataset dir, not by
    # the first path component, or all datasets merge into /kaggle/input/datasets.
    if len(rel_parts) >= 3 and rel_parts[0] in ("datasets", "notebooks", "models", "competitions"):
        return Path(input_root) / rel_parts[0] / rel_parts[1] / rel_parts[2]
    if len(rel_parts) > 1:
        return Path(input_root) / rel_parts[0]
    return parent


def discover_wiki_dir(input_root, chunk_dirs):
    if WIKI_DIR_OVERRIDE:
        return Path(WIKI_DIR_OVERRIDE)
    if not Path(input_root).exists():
        return None
    by_top = {}
    for f in input_root.rglob("*"):
        if not f.is_file() or _under_any(f.parent, chunk_dirs):
            continue
        if _is_wiki_text_file(f):
            try:
                rel = f.relative_to(input_root)
            except ValueError:
                continue
            top = _top_dir(input_root, rel.parts, f.parent)
            by_top[top] = by_top.get(top, 0) + f.stat().st_size
    if not by_top:
        return None
    return max(by_top, key=by_top.get)


def discover_en_dirs(input_root, chunk_dirs):
    if EN_DIR_OVERRIDE:
        return [Path(EN_DIR_OVERRIDE)]
    by_parent = {}
    # English shards on Kaggle are .npy uint16 arrays (namanchanana/fineweb);
    # our own prepared chunks are .bin.  Accept both.
    for pattern in ("*.bin", "*.npy"):
        for f in input_root.rglob(pattern):
            if _under_any(f.parent, chunk_dirs):
                continue
            by_parent[f.parent] = by_parent.get(f.parent, 0) + f.stat().st_size
    return [p for p, _ in sorted(by_parent.items(), key=lambda kv: str(kv[0]))]


def find_resume_checkpoint():
    local = WORKING_ROOT / "l02b-v1-run" / "checkpoint_last.pt"
    if local.exists():
        return local
    cands = sorted(INPUT_ROOT.rglob("checkpoint_last.pt"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


# ---------------- planning ----------------

def estimate_segment_tokens(rate):
    if not rate or rate <= 0:
        return FIRST_SEGMENT_TOKENS
    est = int(rate * SEGMENT_HOURS * 3600)
    return int(min(MAX_SEGMENT_TOKENS, max(MIN_SEGMENT_TOKENS, est)))


def plan_next(state, segment_tokens):
    """Pick the next prep job (+ its token cap) from aggregate chunk state."""
    zh = state["zh_tokens"]
    code = state["code_tokens"]
    per = state["per_source"]

    def src(key):
        return per.get(key, {"tokens": 0, "docs_seen_total": 0, "exhausted": False, "segments": 0})

    wiki = src("zh_wiki")
    if not wiki["exhausted"] and zh < ZH_TARGET_TOKENS:
        return {"source_key": "zh_wiki", "stream": "zh", "source_type": "local", "lang": None,
                "prefix": "l-zh-wiki", "skip_docs": wiki["docs_seen_total"],
                "segment_cap_tokens": ZH_TARGET_TOKENS - zh, "desired_tokens": segment_tokens}
    if zh < ZH_TARGET_TOKENS:
        ocsg = src("zh_ocsg")
        if not ocsg["exhausted"]:
            return {"source_key": "zh_ocsg", "stream": "zh", "source_type": "hf", "lang": None,
                    "prefix": "l-zh-ocsg", "skip_docs": ocsg["docs_seen_total"],
                    "segment_cap_tokens": ZH_TARGET_TOKENS - zh, "desired_tokens": segment_tokens}
    if code < CODE_TARGET_TOKENS:
        best = None
        for lang, target in CODE_LANGUAGE_TARGETS.items():
            p = src(f"code:{lang}")
            if p["exhausted"]:
                continue
            remaining = target - p["tokens"]
            if remaining > 0 and (best is None or remaining > best[0]):
                best = (remaining, lang, p)
        if best is not None:
            remaining, lang, p = best
            return {"source_key": f"code:{lang}", "stream": "code", "source_type": "hf", "lang": lang,
                    "prefix": "l-code-" + re.sub(r"[^a-z0-9]+", "-", lang.lower()).strip("-"),
                    "skip_docs": p["docs_seen_total"],
                    "segment_cap_tokens": min(remaining, CODE_TARGET_TOKENS - code),
                    "desired_tokens": segment_tokens}
        # all allocated languages exhausted: fall back to any non-exhausted code source
        for key, p in sorted(per.items()):
            if key.startswith("code:") and not p["exhausted"]:
                return {"source_key": key, "stream": "code", "source_type": "hf",
                        "lang": key.split(":", 1)[1] if key != "code:local" else None,
                        "prefix": "l-code-extra", "skip_docs": p["docs_seen_total"],
                        "segment_cap_tokens": CODE_TARGET_TOKENS - code,
                        "desired_tokens": segment_tokens}
    return None


def ordered_chunk_dirs(chunks):
    def docs(c):
        return int(c["manifest"].get("docs_seen_total", 0))

    zh_wiki = sorted([c for c in chunks if source_key(c["manifest"]) == "zh_wiki"], key=docs)
    zh_ocsg = sorted([c for c in chunks if source_key(c["manifest"]) == "zh_ocsg"], key=docs)
    lang_order = {lang: i for i, lang in enumerate(CODE_LANGUAGE_TARGETS)}
    code = sorted([c for c in chunks if c["manifest"].get("stream") == "code"],
                  key=lambda c: (lang_order.get(c["manifest"].get("source", {}).get("config"), 99), docs(c)))
    en_prep = sorted([c for c in chunks if c["manifest"].get("stream") == "en"], key=docs)
    return {
        "zh": [c["dir"] for c in zh_wiki + zh_ocsg],
        "code": [c["dir"] for c in code],
        "en_prepared": [c["dir"] for c in en_prep],
    }


def print_state(state):
    log(f"cumulative: zh={state['zh_tokens']:,}/{ZH_TARGET_TOKENS:,}  "
        f"code={state['code_tokens']:,}/{CODE_TARGET_TOKENS:,}  en_prepared={state['en_tokens']:,}")
    for k in sorted(state["per_source"]):
        p = state["per_source"][k]
        log(f"  {k}: tokens={p['tokens']:,} docs_seen_total={p['docs_seen_total']:,} "
            f"segments={p['segments']} exhausted={p['exhausted']}")


# ---------------- tokenizer gate (prep mode) ----------------

def tokenizer_gate(repo, wiki_dir):
    sys.path.insert(0, str(repo / "l_series"))
    import prepare_data as prepmod  # from the cloned repo

    texts = []
    for t in prepmod.iter_local_records(str(wiki_dir), "zh"):
        texts.append(t)
        if len(texts) >= 30:
            break
    if not texts:
        log("WARNING: no Chinese sample docs found in wiki source; skipping tokenizer gate")
        return
    sample = "\n".join(texts)[:200_000]
    tok, _eos = prepmod.load_tokenizer("gpt2")
    ids = tok.encode(sample, add_special_tokens=False).ids
    han = max(1, len(HAN_RE.findall(sample)))
    tok_han = len(ids) / han
    log(f"GPT-2 on Chinese sample: tokens={len(ids):,} tok/char={len(ids) / max(1, len(sample)):.3f} tok/han={tok_han:.3f}")
    try:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor()
        sp.load(str(repo / "spm.model"))
        sids = sp.encode(sample, out_type=int)
        log(f"repo SPM on same sample: tokens={len(sids):,} tok/char={len(sids) / max(1, len(sample)):.3f} tok/han={len(sids) / han:.3f}")
    except Exception as e:
        log(f"(SPM comparison skipped: {e!r}; pip install sentencepiece to enable)")
    if tok_han > TOKENIZER_GATE_TOK_PER_HAN and not FORCE_GPT2:
        raise SystemExit(
            f"STOP: GPT-2 tok/han={tok_han:.2f} > gate {TOKENIZER_GATE_TOK_PER_HAN}. "
            f"Tokenizing the Chinese corpus with GPT-2 now would likely waste GPU compute. "
            f"Options: (1) set FORCE_GPT2=True above to proceed anyway (pipeline test only), or "
            f"(2) stop here, report these numbers, and switch to a dedicated 48k-64k tokenizer first.")


# ---------------- prep mode ----------------

def next_segment_dir(prefix, segment_count):
    idx = segment_count + 1
    while True:
        d = WORKING_ROOT / f"{prefix}-{idx}"
        mf = d / "manifest.json"
        prog = d / "progress.json"
        if mf.exists():
            idx += 1
            continue
        return d  # fresh, or interrupted segment with progress.json -> prepare_data resumes it


def build_prepare_command(repo, job, out_dir, wiki_dir, segment_tokens):
    cmd = [sys.executable, str(repo / "l_series" / "prepare_data.py"),
           "--out-dir", str(out_dir), "--stream", job["stream"],
           "--source-type", job["source_type"], "--max-tokens", str(int(segment_tokens)),
           "--tokenizer", "gpt2", "--skip-docs", str(int(job["skip_docs"]))]
    if job["source_type"] == "local":
        cmd += ["--source-path", str(wiki_dir)]
    elif job["stream"] == "zh":
        cmd += ["--source-repo", ZH_HF_REPO]
    else:
        cmd += ["--source-repo", CODE_HF_REPO]
        if job.get("lang") and job["lang"] != "local":
            cmd += ["--source-config", job["lang"]]
    return cmd


def do_prep(repo):
    chunks = scan_chunks([INPUT_ROOT, WORKING_ROOT])
    wiki_dir = discover_wiki_dir(INPUT_ROOT, [c["dir"] for c in chunks])
    log(f"wiki source dir: {wiki_dir}")
    state = summarize_chunks(chunks)
    print_state(state)

    wiki_state = state["per_source"].get("zh_wiki")
    if not (wiki_state and wiki_state["exhausted"]):
        if wiki_dir is None:
            log("wiki source NOT found. Contents of /kaggle/input (depth<=%d):\n%s"
                % (3, describe_input_tree(INPUT_ROOT)))
            raise SystemExit("No Chinese Wikipedia text source found under /kaggle/input "
                             "(look at the tree printed above). Attach the wiki dataset to this "
                             "notebook, check its file extensions, or set WIKI_DIR_OVERRIDE.")
        tokenizer_gate(repo, wiki_dir)

    rates = {}
    start = time.monotonic()
    budget_sec = SESSION_BUDGET_MINUTES * 60
    env = dict(os.environ, TOKENIZERS_PARALLELISM="true")
    while True:
        chunks = scan_chunks([INPUT_ROOT, WORKING_ROOT])
        state = summarize_chunks(chunks)
        elapsed = time.monotonic() - start
        if elapsed >= budget_sec:
            log(f"session budget {SESSION_BUDGET_MINUTES} min reached; stopping before a new segment")
            break
        job = plan_next(state, FIRST_SEGMENT_TOKENS)
        if job is None:
            log("all reachable stream targets are satisfied (or sources exhausted); prep done")
            break
        rate = rates.get(job["source_key"])
        seg_tokens = min(estimate_segment_tokens(rate), job["segment_cap_tokens"])
        if rate:
            remaining = budget_sec - elapsed
            if seg_tokens / rate > remaining:
                seg_tokens = int(rate * remaining // 10_000_000 * 10_000_000)
                if seg_tokens < MIN_SEGMENT_TOKENS:
                    log("remaining budget too small for a minimum segment; stopping")
                    break
        seg_tokens = max(MIN_SEGMENT_TOKENS, int(seg_tokens))
        seg_tokens = min(seg_tokens, job["segment_cap_tokens"]) if job["segment_cap_tokens"] >= MIN_SEGMENT_TOKENS else job["segment_cap_tokens"]
        out_dir = next_segment_dir(job["prefix"], state["per_source"].get(job["source_key"], {}).get("segments", 0))
        cmd = build_prepare_command(repo, job, out_dir, wiki_dir, seg_tokens)
        log(f"segment job={job['source_key']} tokens={seg_tokens:,} -> {out_dir}")
        log("CMD: " + " ".join(cmd))
        t0 = time.monotonic()
        try:
            rc = subprocess.run(cmd, env=env).returncode
        except KeyboardInterrupt:
            log("interrupted during segment; its progress.json is in the output dir. "
                "Re-run this same cell to resume, or Save Version now.")
            return
        dur = max(1e-9, time.monotonic() - t0)
        mf = out_dir / "manifest.json"
        if rc != 0 or not mf.exists():
            log(f"ERROR: segment failed (rc={rc}, manifest exists={mf.exists()}). Stopping; fix the error above and re-run.")
            return
        m = json.loads(mf.read_text(encoding="utf-8"))
        this_run = int(m.get("tokens_written_this_run", 0))
        if this_run > 0:
            rates[job["source_key"]] = this_run / dur
        log(f"segment done: tokens_this_run={this_run:,} docs_seen_total={m.get('docs_seen_total')} "
            f"stop={m.get('stop_reason')} rate={this_run / dur:,.0f} tok/s")
        log(">>> If you stop here: Save Version NOW (first time create dataset 'l-series-data-v1'), "
            "then attach it in the next session and run this same code again.")
    log("final cumulative state:")
    print_state(summarize_chunks(scan_chunks([INPUT_ROOT, WORKING_ROOT])))
    log("SAVE VERSION now before ending the session (create/update dataset 'l-series-data-v1').")


# ---------------- train modes ----------------

def build_train_command(repo, mode, zh_dirs, code_dirs, en_dirs, resume_path):
    if mode == "bench":
        out_dir = WORKING_ROOT / "l02b-v1-bench"
        max_minutes, save_min, save_steps, log_steps = BENCH_MAX_MINUTES, 5, 50, 10
        resume_arg = []
    elif mode == "resume":
        out_dir = WORKING_ROOT / "l02b-v1-run"
        max_minutes, save_min, save_steps, log_steps = TRAIN_MAX_MINUTES, 15, 500, 20
        resume_arg = ["--resume", str(resume_path)]
    else:  # formal
        out_dir = WORKING_ROOT / "l02b-v1-run"
        max_minutes, save_min, save_steps, log_steps = TRAIN_MAX_MINUTES, 15, 500, 20
        resume_arg = []
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={GPUS_PER_NODE}",
           str(repo / "l_series" / "train.py")]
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


def do_train(repo, mode):
    chunks = scan_chunks([INPUT_ROOT, WORKING_ROOT])
    ordered = ordered_chunk_dirs(chunks)
    chunk_dirs = [c["dir"] for c in chunks]
    en_dirs = ordered["en_prepared"] if ordered["en_prepared"] else discover_en_dirs(INPUT_ROOT, chunk_dirs)
    log(f"zh chunk dirs ({len(ordered['zh'])}): {ordered['zh']}")
    log(f"code chunk dirs ({len(ordered['code'])}): {ordered['code']}")
    log(f"en dirs ({len(en_dirs)}): {en_dirs}")
    if not ordered["zh"]:
        raise SystemExit("No prepared zh chunk dirs found. Run MODE='prep' in a CPU notebook first "
                         "(and attach the resulting l-series-data-v1 dataset here).")
    if not en_dirs:
        raise SystemExit("No English token shard dirs found under /kaggle/input. "
                         "Attach the FineWeb-Edu shards dataset, or set EN_DIR_OVERRIDE.")
    resume_path = None
    if mode == "resume":
        resume_path = find_resume_checkpoint()
        if resume_path is None:
            raise SystemExit("MODE='resume' but no checkpoint_last.pt found in inputs/working. "
                             "Attach the previous leg's output dataset (l02b-v1-ckpt).")
        log(f"resume checkpoint: {resume_path}")
        # If resuming into the same working out-dir, train.py --resume auto would also find it;
        # an explicit path works for the cross-session case too.
        if resume_path.parent.parent == WORKING_ROOT:
            resume_path = None  # let --resume auto find WORKING_ROOT/l02b-v1-run/checkpoint_last.pt
    cmd, out_dir = build_train_command(repo, mode, ordered["zh"], ordered["code"], en_dirs, resume_path)
    env = dict(os.environ)
    env.setdefault("NCCL_P2P_DISABLE", "1")
    env.setdefault("NCCL_IB_DISABLE", "1")
    log("CMD: " + " ".join(cmd))
    try:
        rc = subprocess.run(cmd, env=env).returncode
    except KeyboardInterrupt:
        log("interrupted; last periodic checkpoint should be in the out dir. Save Version to keep it.")
        return
    info_path = out_dir / "checkpoint_last.info.json"
    if info_path.exists():
        log("checkpoint info: " + info_path.read_text(encoding="utf-8").replace("\n", " "))
    if rc != 0:
        log(f"ERROR: training exited rc={rc}. See log above.")
        return
    log(f"DONE mode={mode}. SAVE VERSION now (dataset 'l02b-v1-ckpt') before closing the session, "
        f"then next leg: attach that dataset and set MODE='resume'.")


# ---------------- plan / main ----------------

def do_plan(repo):
    chunks = scan_chunks([INPUT_ROOT, WORKING_ROOT])
    chunk_dirs = [c["dir"] for c in chunks]
    log(f"repo: {repo}")
    log(f"wiki dir: {discover_wiki_dir(INPUT_ROOT, chunk_dirs)}")
    log(f"en dirs: {discover_en_dirs(INPUT_ROOT, chunk_dirs)}")
    log(f"resume checkpoint: {find_resume_checkpoint()}")
    state = summarize_chunks(chunks)
    print_state(state)
    job = plan_next(state, FIRST_SEGMENT_TOKENS)
    log(f"next prep job: {job}")
    ordered = ordered_chunk_dirs(chunks)
    log(f"train zh dirs: {ordered['zh']}")
    log(f"train code dirs: {ordered['code']}")
    log(f"train en_prepared dirs: {ordered['en_prepared']}")


def main():
    log(f"MODE={MODE} input={INPUT_ROOT} working={WORKING_ROOT}")
    repo = ensure_repo()
    if MODE == "plan":
        do_plan(repo)
    elif MODE == "prep":
        do_prep(repo)
    elif MODE in ("bench", "formal", "resume"):
        do_train(repo, MODE)
    else:
        raise SystemExit(f"unknown MODE={MODE!r} (expected plan/prep/bench/formal/resume)")


if __name__ == "__main__":
    main()
