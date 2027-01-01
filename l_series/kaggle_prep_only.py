"""Kaggle: generate the L-series corpus dataset ONLY (no training code).

Paste THE WHOLE FILE over the default cell in a CPU notebook and run it
(Internet=On).  It will:

1. Find (or clone, or pull) this repo and auto-discover the mounted Chinese
   Wikipedia text under /kaggle/input (.txt / .txt.gz / .jsonl / .parquet,
   case-insensitive).  It also reads the manifests of any chunks from a
   previously saved dataset, so re-running continues where the last session
   stopped (docs_seen_total is the resume cursor; never rename/reorder chunk
   dirs, only append new ones).
2. Measure GPT-2 tokenizer efficiency on a real Chinese sample and STOP
   before tokenizing anything if tok/han > gate (override: FORCE_GPT2=True).
3. Prepare the corpus in resumable segments -- Chinese Wikipedia first,
   then OpenCSG Chinese (HF streaming), then Stack-Edu code by language --
   writing uint16 shard dirs to /kaggle/working/l-* until the session time
   budget is used up.  A segment boundary is just a new directory, so a
   session can end at any segment end.
4. Print a reminder: click SAVE VERSION (first time: create private dataset
   `l-series-data-v1`) before closing the session, then attach that dataset
   in the next session and run this same cell again to continue.

Only the CONFIG block below needs editing.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# ================= CONFIG (edit these) =================
SESSION_BUDGET_MINUTES = 600        # stop launching new segments after this
FIRST_SEGMENT_TOKENS = 100_000_000  # first segment per source (later sized by measured rate)
SEGMENT_HOURS = 4.0                 # target duration of later segments
MIN_SEGMENT_TOKENS = 10_000_000
MAX_SEGMENT_TOKENS = 1_500_000_000
TOKENIZER_GATE_TOK_PER_HAN = 1.6    # stop if GPT-2 looks this wasteful on Chinese
FORCE_GPT2 = False                  # True = ignore the tokenizer gate
WIKI_DIR_OVERRIDE = ""              # e.g. "/kaggle/input/plaintext-wikipedia-full-chinese" (auto-discovered if empty)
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
    print("[prep-only]", *a, flush=True)


# ---------------- repo bootstrap ----------------

def _is_repo(p):
    p = Path(p)
    return (p / "l_series" / "prepare_data.py").exists() and (p / "l_series" / "train.py").exists()


def ensure_repo():
    clone_dest = WORKING_ROOT / "EEA-api"
    candidates = []
    env_dir = os.environ.get("EEA_API_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates += [Path.cwd(), WORKING_ROOT, clone_dest]
    for c in candidates:
        if _is_repo(c):
            if c == clone_dest:  # our own Kaggle clone: refresh it
                subprocess.run(["git", "-C", str(c), "pull", "--ff-only"], check=False,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            log(f"repo found at {c}")
            return c
    WORKING_ROOT.mkdir(parents=True, exist_ok=True)
    if clone_dest.exists() and any(clone_dest.iterdir()):
        raise SystemExit(f"{clone_dest} exists but is not an EEA-api clone; remove it or set EEA_API_DIR")
    log(f"cloning {REPO_URL} (branch {REPO_BRANCH}) -> {clone_dest} ...")
    subprocess.run(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, str(clone_dest)], check=True)
    if not _is_repo(clone_dest):
        raise SystemExit(f"clone finished but l_series/ not found in {clone_dest}")
    return clone_dest


# ---------------- discovery of existing chunks ----------------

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
    return f"{stream}:unknown"


def summarize_chunks(chunks):
    state = {"zh_tokens": 0, "code_tokens": 0, "per_source": {}}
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
    return state


def print_state(state):
    log(f"cumulative: zh={state['zh_tokens']:,}/{ZH_TARGET_TOKENS:,}  "
        f"code={state['code_tokens']:,}/{CODE_TARGET_TOKENS:,}")
    for k in sorted(state["per_source"]):
        p = state["per_source"][k]
        log(f"  {k}: tokens={p['tokens']:,} docs_seen_total={p['docs_seen_total']:,} "
            f"segments={p['segments']} exhausted={p['exhausted']}")


# ---------------- wiki source discovery ----------------

def _is_wiki_text_file(path):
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
            dirnames[:] = []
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
            rel = f.relative_to(input_root)
            top = _top_dir(input_root, rel.parts, f.parent)
            by_top[top] = by_top.get(top, 0) + f.stat().st_size
    if not by_top:
        return None
    return max(by_top, key=by_top.get)


# ---------------- planning ----------------

def estimate_segment_tokens(rate):
    if not rate or rate <= 0:
        return FIRST_SEGMENT_TOKENS
    est = int(rate * SEGMENT_HOURS * 3600)
    return int(min(MAX_SEGMENT_TOKENS, max(MIN_SEGMENT_TOKENS, est)))


def plan_next(state, segment_tokens):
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
        for key, p in sorted(per.items()):
            if key.startswith("code:") and not p["exhausted"]:
                return {"source_key": key, "stream": "code", "source_type": "hf",
                        "lang": key.split(":", 1)[1] if key != "code:local" else None,
                        "prefix": "l-code-extra", "skip_docs": p["docs_seen_total"],
                        "segment_cap_tokens": CODE_TARGET_TOKENS - code,
                        "desired_tokens": segment_tokens}
    return None


# ---------------- tokenizer gate ----------------

def tokenizer_gate(repo, wiki_dir):
    sys.path.insert(0, str(repo / "l_series"))
    import prepare_data as prepmod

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


# ---------------- segment loop ----------------

def next_segment_dir(prefix, segment_count):
    idx = segment_count + 1
    while True:
        d = WORKING_ROOT / f"{prefix}-{idx}"
        if (d / "manifest.json").exists():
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


def main():
    log(f"input={INPUT_ROOT} working={WORKING_ROOT}")
    repo = ensure_repo()

    chunks = scan_chunks([INPUT_ROOT, WORKING_ROOT])
    wiki_dir = discover_wiki_dir(INPUT_ROOT, [c["dir"] for c in chunks])
    log(f"wiki source dir: {wiki_dir}")
    state = summarize_chunks(chunks)
    print_state(state)

    wiki_state = state["per_source"].get("zh_wiki")
    if not (wiki_state and wiki_state["exhausted"]):
        if wiki_dir is None:
            log("wiki source NOT found. Contents of /kaggle/input:\n" + describe_input_tree(INPUT_ROOT))
            raise SystemExit("No Chinese Wikipedia text source found under /kaggle/input "
                             "(see tree above). Attach the Plaintext Wikipedia (Chinese) dataset, "
                             "or set WIKI_DIR_OVERRIDE.")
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
            log("all reachable stream targets are satisfied (or sources exhausted); dataset generation done")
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
        log(">>> If you stop here: Save Version NOW (first time create private dataset "
            "'l-series-data-v1'), then attach it next session and run this same code again.")
    log("final cumulative state:")
    print_state(summarize_chunks(scan_chunks([INPUT_ROOT, WORKING_ROOT])))
    log("SAVE VERSION now (create/update dataset 'l-series-data-v1') before ending the session.")


if __name__ == "__main__":
    main()
