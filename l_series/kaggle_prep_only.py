"""Kaggle: generate the complete L-series corpus dataset (zh + en + code).

Paste THE WHOLE FILE over the default cell in a CPU notebook, attach the
Plaintext Wikipedia (Chinese) and FineWeb-Edu datasets, turn Internet=On,
and run it.  It generates resumable uint16 chunk dirs under
/kaggle/working/l-* in this order:

  1. zh wiki   -- tokenize the mounted Chinese Wikipedia .txt shards
  2. en        -- convert the mounted FineWeb-Edu .npy shards (GPT-2 tokens
                  already) into .bin chunks, up to 6.3B tokens
  3. zh ocsg / code -- interleaved: stream-tokenize OpenCSG Chinese and
                  Stack-Edu code (7 languages) from Hugging Face

Chunk manifests (docs_seen_total / token totals) are the resume cursors:
Save Version (create/update private dataset `l-series-data-v1`) before
ending a session, attach that dataset next session, run this same cell
again, and it continues.  Never rename/reorder existing chunk dirs.

FORCE_GPT2 defaults to True: the gate still measures and prints GPT-2
tok/han on a real Chinese sample (measured 2.523 on Kaggle), but proceeds
with a warning, matching the pre-tokenized English shards.  Set it to
False to stop at the gate instead.  Only the CONFIG block needs editing.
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
TOKENIZER_GATE_TOK_PER_HAN = 1.6    # measured GPT-2 = 2.523 (see README section 2)
FORCE_GPT2 = True                   # True = proceed with GPT-2 despite the gate
WIKI_DIR_OVERRIDE = ""              # e.g. "/kaggle/input/datasets/ffatty/plaintext-wikipedia-full-chinese"
EN_DIR_OVERRIDE = ""                # e.g. "/kaggle/input/datasets/namanchanana/fineweb"
# ======================================================

REPO_URL = "https://github.com/tryoooooofff/EEA-api.git"
REPO_BRANCH = "arena/242d2736-eea-api"
ZH_TARGET_TOKENS = 9_900_000_000
EN_TARGET_TOKENS = 6_300_000_000
CODE_TARGET_TOKENS = 1_800_000_000
ZH_HF_REPO = "opencsg/chinese-fineweb-edu"
CODE_HF_REPO = "HuggingFaceTB/stack-edu"
CODE_LANGUAGE_TARGETS = {
    "Python": 600_000_000, "Java": 300_000_000, "JavaScript": 250_000_000,
    "C++": 200_000_000, "Go": 150_000_000, "Rust": 150_000_000, "C": 150_000_000,
}
EN_SHARD_TOKENS = 25_000_000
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
            if c == clone_dest:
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


# ---------------- existing chunks ----------------

def _under_any(path, dirs):
    for d in dirs:
        try:
            path.relative_to(d)
            return True
        except ValueError:
            continue
    return False


def scan_chunks(roots):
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
    if stream == "en":
        return "en_tokenized"
    if stream == "zh" and src.get("type") == "local":
        return "zh_wiki"
    if stream == "zh":
        return "zh_ocsg"
    if stream == "code":
        return f"code:{src.get('config') or 'local'}"
    return f"{stream}:unknown"


def summarize_chunks(chunks):
    state = {"zh_tokens": 0, "en_tokens": 0, "code_tokens": 0, "per_source": {}}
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
        elif m.get("stream") == "en":
            state["en_tokens"] += int(total)
        elif m.get("stream") == "code":
            state["code_tokens"] += int(total)
    return state


def print_state(state):
    log(f"cumulative: zh={state['zh_tokens']:,}/{ZH_TARGET_TOKENS:,}  "
        f"en={state['en_tokens']:,}/{EN_TARGET_TOKENS:,}  "
        f"code={state['code_tokens']:,}/{CODE_TARGET_TOKENS:,}")
    for k in sorted(state["per_source"]):
        p = state["per_source"][k]
        log(f"  {k}: tokens={p['tokens']:,} docs_seen_total={p['docs_seen_total']:,} "
            f"segments={p['segments']} exhausted={p['exhausted']}")


# ---------------- mounted-source discovery ----------------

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
    # Kaggle mounts under /kaggle/input/datasets/<owner>/<slug>/...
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


def discover_en_dir(input_root, chunk_dirs):
    """Mounted FineWeb-Edu dir (.npy or .bin shards), largest candidate wins."""
    if EN_DIR_OVERRIDE:
        return Path(EN_DIR_OVERRIDE)
    if not Path(input_root).exists():
        return None
    by_parent = {}
    for pattern in ("*.npy", "*.bin"):
        for f in input_root.rglob(pattern):
            if _under_any(f.parent, chunk_dirs):
                continue
            by_parent[f.parent] = by_parent.get(f.parent, 0) + f.stat().st_size
    if not by_parent:
        return None
    return max(by_parent, key=by_parent.get)


# ---------------- planning ----------------

def estimate_segment_tokens(rate):
    if not rate or rate <= 0:
        return FIRST_SEGMENT_TOKENS
    est = int(rate * SEGMENT_HOURS * 3600)
    return int(min(MAX_SEGMENT_TOKENS, max(MIN_SEGMENT_TOKENS, est)))


def _next_code_job(state, segment_tokens):
    code = state["code_tokens"]
    per = state["per_source"]

    def src(key):
        return per.get(key, {"tokens": 0, "docs_seen_total": 0, "exhausted": False, "segments": 0})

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


def plan_next(state, segment_tokens, en_available=True):
    zh = state["zh_tokens"]
    en = state["en_tokens"]
    per = state["per_source"]

    def src(key):
        return per.get(key, {"tokens": 0, "docs_seen_total": 0, "exhausted": False, "segments": 0})

    wiki = src("zh_wiki")
    if not wiki["exhausted"] and zh < ZH_TARGET_TOKENS:
        return {"source_key": "zh_wiki", "stream": "zh", "source_type": "local", "lang": None,
                "prefix": "l-zh-wiki", "skip_docs": wiki["docs_seen_total"],
                "segment_cap_tokens": ZH_TARGET_TOKENS - zh, "desired_tokens": segment_tokens}
    if en_available and en < EN_TARGET_TOKENS:
        p = src("en_tokenized")
        if not p["exhausted"]:
            return {"source_key": "en_tokenized", "stream": "en", "source_type": "converted", "lang": None,
                    "prefix": "l-en-fineweb", "skip_docs": en,
                    "segment_cap_tokens": EN_TARGET_TOKENS - en, "desired_tokens": segment_tokens}
    ocsg = src("zh_ocsg")
    ocsg_active = zh < ZH_TARGET_TOKENS and not ocsg["exhausted"]
    code_job = _next_code_job(state, segment_tokens) if state["code_tokens"] < CODE_TARGET_TOKENS else None
    if ocsg_active and code_job is not None:
        code_segments = sum(p["segments"] for k, p in per.items() if k.startswith("code:"))
        if ocsg["segments"] > code_segments:
            return code_job  # interleave so code appears in the dataset early
    if ocsg_active:
        return {"source_key": "zh_ocsg", "stream": "zh", "source_type": "hf", "lang": None,
                "prefix": "l-zh-ocsg", "skip_docs": ocsg["docs_seen_total"],
                "segment_cap_tokens": ZH_TARGET_TOKENS - zh, "desired_tokens": segment_tokens}
    return code_job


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
            f"Options: (1) set FORCE_GPT2=True above to proceed anyway (pipeline test only), or "
            f"(2) stop here, report these numbers, and switch to a dedicated 48k-64k tokenizer first.")
    if tok_han > TOKENIZER_GATE_TOK_PER_HAN:
        log(f"WARNING: GPT-2 tok/han={tok_han:.2f} exceeds gate {TOKENIZER_GATE_TOK_PER_HAN} but "
            f"FORCE_GPT2=True; proceeding (Chinese will cost ~{tok_han:.2f} tokens/han).")


# ---------------- segment execution ----------------

def next_segment_dir(prefix, segment_count):
    idx = segment_count + 1
    while True:
        d = WORKING_ROOT / f"{prefix}-{idx}"
        if (d / "manifest.json").exists():
            idx += 1
            continue
        return d  # fresh, or interrupted segment -> rewritten deterministically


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


def run_en_segment(repo, job, out_dir, en_dir, seg_tokens):
    """Convert mounted FineWeb-Edu shards (.npy/.bin) to .bin chunks.

    The resume cursor is a global token offset (job["skip_docs"] = tokens
    already converted): TokenStream concatenates the mounted shards in
    order (the val shard is excluded by name) and we copy out the next
    slice.  Deterministic, so rewriting an interrupted segment is safe.
    """
    sys.path.insert(0, str(repo / "l_series"))
    from data import TokenStream

    stream = TokenStream([str(en_dir)], name="en")
    start = int(job["skip_docs"])
    count = max(0, min(int(seg_tokens), stream.total_tokens - start))
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shard-*.bin"):
        old.unlink()  # no manifest yet -> this segment restarts from `start`
    shards = []
    written = 0
    idx = 0
    while written < count:
        shard_tokens = min(EN_SHARD_TOKENS, count - written)
        shard_name = f"shard-{idx:05d}.bin"
        with open(out_dir / shard_name, "wb") as fh:
            done = 0
            while done < shard_tokens:
                n = min(5_000_000, shard_tokens - done)
                fh.write(stream.read(start + written + done, n).tobytes())
                done += n
        shards.append({"file": shard_name, "tokens": shard_tokens, "bytes": shard_tokens * 2})
        written += shard_tokens
        idx += 1
    manifest = {
        "kind": "l_series_corpus_chunk",
        "stream": "en",
        "source": {"type": "local", "config": None, "path": str(en_dir),
                   "note": "converted from mounted .npy/.bin FineWeb-Edu shards"},
        "tokenizer": "gpt2",
        "tokens_written_this_run": count,
        "tokens_written_total_in_dir": count,
        "docs_seen_total": start + count,  # for en chunks: cumulative token offset
        "shards": shards,
        "stop_reason": "source_exhausted" if start + count >= stream.total_tokens else "segment_complete",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out_dir / "manifest.json")
    return count


def main():
    log(f"input={INPUT_ROOT} working={WORKING_ROOT}")
    repo = ensure_repo()

    chunks = scan_chunks([INPUT_ROOT, WORKING_ROOT])
    chunk_dirs = [c["dir"] for c in chunks]
    wiki_dir = discover_wiki_dir(INPUT_ROOT, chunk_dirs)
    en_dir = discover_en_dir(INPUT_ROOT, chunk_dirs)
    log(f"wiki source dir: {wiki_dir}")
    log(f"en source dir: {en_dir}")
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
    if en_dir is None and state["en_tokens"] < EN_TARGET_TOKENS:
        log("WARNING: no English FineWeb-Edu shards mounted; this run will generate zh+code only. "
            "Attach dataset namanchanana/fineweb to include en.")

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
        job = plan_next(state, FIRST_SEGMENT_TOKENS, en_available=en_dir is not None)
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
        log(f"segment job={job['source_key']} tokens={seg_tokens:,} -> {out_dir}")
        t0 = time.monotonic()
        if job["stream"] == "en":
            this_count = run_en_segment(repo, job, out_dir, en_dir, seg_tokens)
            rc = 0 if (out_dir / "manifest.json").exists() else 1
            log(f"en conversion: tokens={this_count:,}")
        else:
            cmd = build_prepare_command(repo, job, out_dir, wiki_dir, seg_tokens)
            log("CMD: " + " ".join(cmd))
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
