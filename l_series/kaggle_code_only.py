"""Kaggle: generate ONLY the code corpus (1.8B tokens) and bundle the zh tail.

Run in ONE interactive cell (Internet=On) in a CPU notebook.  Expected state
when the cell starts: /kaggle/working already holds the two zh tail dirs
(l-zh-ocsg-16, l-zh-ocsg-17 -- e.g. copied from the kagglehub download of
notebook2204ebab8b/versions/2).  Stray entries like .virtual_documents,
__pycache__, remove_papermill_header.py are removed automatically so the
saved version contains ONLY chunk dirs.

Why one dataset cannot hold everything: the zh main body (22 chunks) is
19.42 GB and working is capped at ~20 GB.  So this script produces ONE
dataset containing tail + code (~4.0 GB):
    l-series-code-v1 = l-zh-ocsg-16 + l-zh-ocsg-17 + l-code-*   (~4.0 GB)
and training mounts only three things:
    main-body notebook output + l-series-code-v1 + fineweb

Inputs to attach:
  1. zavadskyy/lots-of-code                       (python.txt, java.txt, ...)
  2. l-series-zh-tail dataset OR previous l-series-code-v1 dataset (only for
     resume sessions; not needed if the tail dirs are already in working)

Resume across sessions: attach the previous `l-series-code-v1` dataset as
Input and rerun this same cell.  Its tail + code chunks are copied back into
working (they always fit: <= 4 GB) and generation continues from the
manifests' docs_seen cursors.  Never rename/reorder chunk dirs.

Output cleanliness: repo clone and tokenizer cache live in /tmp; working holds
only l-* chunk dirs.  Tail dirs are never renamed, reordered or rewritten.

Startup check (must match before letting it run):
  [code-only] code-only 2027-01-02-code-r2 ...
  [code-only] code files resolved: Python=python.txt, Java=java.txt,
               JavaScript=js.txt, C++=cpp.txt, Go=go.txt, Rust=rust.txt, C=c.txt
  [code-only] zh tail in working: l-zh-ocsg-16=..., l-zh-ocsg-17=...  total=191,892,803
  [code-only] cumulative: code=0/1,800,000,000  tail=191,892,803
  [code-only] segment job=code:Python tokens=100,000,000 -> /kaggle/working/l-code-python-1
"""

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

# ================= CONFIG (edit these) =================
SCRIPT_VERSION = "2027-01-02-code-r2"  # printed at startup; logs prove which version ran
SESSION_BUDGET_MINUTES = 480        # stop launching new segments after this (leaves room for Save Version)
FIRST_SEGMENT_TOKENS = 100_000_000  # first segment per language (later sized by measured rate)
SEGMENT_HOURS = 4.0                 # target duration of later segments
MIN_SEGMENT_TOKENS = 10_000_000
MAX_SEGMENT_TOKENS = 500_000_000    # per segment (1 GB of .bin) -- frequent save points
STALL_TIMEOUT_MINUTES = 10          # terminate a tokenize subprocess after this silence
DISK_RESERVE_BYTES = 1_500_000_000  # keep this much /kaggle/working space free, always
WORKING_QUOTA_BYTES = 19_000_000_000  # assumed Kaggle working cap (~20 GB)

CODE_TARGET_TOKENS = 1_800_000_000  # total code budget (10% of the 18B corpus)
CODE_LANGUAGE_TARGETS = {           # per-language upper bounds; shortfalls are backfilled
    "Python": 600_000_000, "Java": 300_000_000, "JavaScript": 500_000_000,
    "C++": 300_000_000, "Go": 250_000_000, "Rust": 150_000_000, "C": 250_000_000,
}
CODE_FILE_MAP = {  # Lots of code (zavadskyy/lots-of-code) per-language .txt files
    "Python": "python.txt", "Java": "java.txt", "JavaScript": "js.txt",
    "C++": "cpp.txt", "Go": "go.txt", "Rust": "rust.txt", "C": "c.txt",
}
CODE_PREFIX_MAP = {  # explicit segment prefixes (C and C++ would collide as "l-code-c")
    "Python": "l-code-python", "Java": "l-code-java", "JavaScript": "l-code-js",
    "C++": "l-code-cpp", "Go": "l-code-go", "Rust": "l-code-rust", "C": "l-code-c",
}
CODE_STEM_ALIASES = {  # tolerated filename stems per language (case-insensitive)
    "JavaScript": ("js", "javascript"), "C++": ("cpp", "c++", "cplusplus", "cplus"),
    "Python": ("python", "py"), "Java": ("java",), "Go": ("go", "golang"),
    "Rust": ("rust", "rs"), "C": ("c",),
}

INCLUDE_ZH_TAIL = True              # bundle l-zh-ocsg-16/17 into working so one dataset = tail + code
TAIL_SEGMENT_NAMES = ("l-zh-ocsg-16", "l-zh-ocsg-17")
TAIL_MIN_TOKENS = 190_000_000       # expected 191,892,803; fail fast if tail is missing/incomplete

# Known non-chunk junk that must never end up in the saved dataset (Kaggle
# creates .virtual_documents for the notebook Python tooling; papermill /
# old runs leave the rest).  Removed at start and at end of the run.
STRAY_TOP_DIRS = (".virtual_documents", "__pycache__", ".ipynb_checkpoints", "EEA-api", "hf-cache")
STRAY_TOP_FILES = ("remove_papermill_header.py",)

CODE_DIR_OVERRIDE = ""              # e.g. "/kaggle/input/datasets/zavadskyy/lots-of-code"
# ======================================================

REPO_URL = "https://github.com/tryoooooofff/EEA-api.git"
REPO_BRANCH = "arena/242d2736-eea-api"
INPUT_ROOT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
WORKING_ROOT = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
SCRATCH_ROOT = Path(os.environ.get("KAGGLE_SCRATCH_DIR", "/tmp"))
REPO_CLONE_DEST = SCRATCH_ROOT / "EEA-api"
TOKENIZER_CACHE_DIR = SCRATCH_ROOT / "hf-cache"

# Force plain-HTTP HF downloads (Xet hangs behind Kaggle's proxy).
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")


def log(*a):
    print("[code-only]", *a, flush=True)


# ---------------- repo bootstrap (into /tmp scratch, keeps output clean) ----------------

def _is_repo(p):
    p = Path(p)
    return (p / "l_series" / "prepare_data.py").exists() and (p / "l_series" / "train.py").exists()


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


# ---------------- mounted-source discovery ----------------

def describe_input_tree(input_root, max_depth=3, max_lines=120):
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


def discover_code_dir(input_root):
    """Mounted Lots of code dir: parent containing the per-language .txt files."""
    if CODE_DIR_OVERRIDE:
        return Path(CODE_DIR_OVERRIDE)
    if not Path(input_root).exists():
        return None
    wanted = set()
    for stems in CODE_STEM_ALIASES.values():
        wanted.update(stems)
    matched = {}
    for f in Path(input_root).rglob("*.txt"):
        stem = f.stem.lower()
        if stem not in wanted:
            continue
        entry = matched.setdefault(f.parent, [set(), 0])
        entry[0].add(stem)
        entry[1] += f.stat().st_size
    if not matched:
        return None
    return max(matched, key=lambda p: (len(matched[p][0]), matched[p][1]))


def resolve_code_file(code_dir, lang):
    """Find the actual file for a language inside the Lots of code dir,
    tolerating case and stem aliases (e.g. JavaScript -> js.txt)."""
    if not code_dir:
        return None
    code_dir = Path(code_dir)
    wanted = {s.lower() for s in CODE_STEM_ALIASES.get(lang, ())}
    wanted.add(Path(CODE_FILE_MAP[lang]).stem.lower())
    wanted.add(lang.lower())
    for f in sorted(code_dir.iterdir()):
        if f.is_file() and f.stem.lower() in wanted and f.name.lower().endswith(".txt"):
            return f
    for f in code_dir.rglob("*.txt"):
        if f.stem.lower() in wanted:
            return f
    return None


# ---------------- disk helpers ----------------

def _dir_size_bytes(path):
    total = 0
    for f in Path(path).rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def working_free_bytes():
    WORKING_ROOT.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(WORKING_ROOT).free


def working_used_bytes():
    if not WORKING_ROOT.exists():
        return 0
    return _dir_size_bytes(WORKING_ROOT)


def cap_segment_by_disk(seg_tokens):
    """Shrink a segment so its .bin output fits BOTH filesystem free space
    and the assumed working quota (minus DISK_RESERVE_BYTES)."""
    by_free = max(0, working_free_bytes() - DISK_RESERVE_BYTES) // 2
    by_quota = max(0, WORKING_QUOTA_BYTES - working_used_bytes() - DISK_RESERVE_BYTES) // 2
    alloc_tokens = min(by_free, by_quota)
    if seg_tokens <= alloc_tokens:
        return seg_tokens
    capped = (alloc_tokens // 10_000_000) * 10_000_000
    return capped if capped >= MIN_SEGMENT_TOKENS else 0


# ---------------- working-dir hygiene ----------------

def cleanup_working():
    """Remove non-chunk strays (Kaggle .virtual_documents, caches, papermill
    leftovers, legacy repo clones) so the saved dataset holds ONLY chunk dirs.
    Never touches l-* dirs."""
    removed = []
    for name in STRAY_TOP_DIRS:
        p = WORKING_ROOT / name
        if p.exists():
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
            removed.append(name)
    for name in STRAY_TOP_FILES:
        p = WORKING_ROOT / name
        if p.exists():
            p.unlink(missing_ok=True)
            removed.append(name)
    for p in sorted(WORKING_ROOT.rglob("__pycache__"), key=lambda x: -len(str(x))):
        shutil.rmtree(p, ignore_errors=True)
    if removed:
        log(f"cleaned working strays: {removed}")
    return removed


# ---------------- chunk scanning ----------------

def _read_manifest(d):
    mf = Path(d) / "manifest.json"
    if not mf.exists():
        return None
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
    except Exception:
        return None
    if data.get("kind") != "l_series_corpus_chunk":
        return None
    if not any(Path(d).glob("*.bin")):
        return None
    return data


def find_chunk_dirs(roots, prefixes):
    """All chunk dirs under roots whose name starts with any prefix.
    Later roots win on duplicate names (working overrides input)."""
    found = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for mf in sorted(root.rglob("manifest.json")):
            d = mf.parent
            if not any(d.name.startswith(p) for p in prefixes):
                continue
            data = _read_manifest(d)
            if data is None:
                continue
            found[d.name] = {"dir": d, "manifest": data}
    return found


def find_tail_dirs(roots):
    """Find the two zh tail dirs (manifest-backed) under roots."""
    found = {}
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for name in TAIL_SEGMENT_NAMES:
            if name in found:
                continue
            for d in sorted(root.rglob(name)):
                if not d.is_dir():
                    continue
                data = _read_manifest(d)
                if data is None or data.get("stream") != "zh":
                    continue
                found[name] = {"dir": d, "manifest": data}
                break
    return found


def chunk_tokens(m):
    total = m.get("tokens_written_total_in_dir")
    if total is None:
        total = sum(int(s.get("tokens", 0)) for s in m.get("shards", []))
    return int(total)


def tail_total_tokens(tail_dirs):
    return sum(chunk_tokens(v["manifest"]) for v in tail_dirs.values())


def copy_into_working(src_dirs):
    """Copy missing l-* dirs (tail + previous code chunks) from input into
    working so the next Save Version snapshot contains old + new chunks."""
    copied = []
    free = working_free_bytes()
    reserve = DISK_RESERVE_BYTES
    for name, src in sorted(src_dirs.items()):
        dest = WORKING_ROOT / name
        if dest.exists():
            continue
        size = _dir_size_bytes(src)
        if size > max(0, free - reserve):
            log(f"WARNING: {name} ({size / 1e9:.2f} GB) does not fit in working "
                f"(free={free / 1e9:.2f} GB, reserve={reserve / 1e9:.1f} GB); skipped copy-back")
            continue
        log(f"copying previous {name} ({size / 1e9:.2f} GB) into working ...")
        shutil.copytree(src, dest)
        copied.append(dest)
        free -= size
    if copied:
        log(f"copied back {len(copied)} dir(s) into working")
    return copied


# ---------------- tokenizer (download once into /tmp cache) ----------------

def resolve_tokenizer():
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo_id="openai-community/gpt2", filename="tokenizer.json",
                            local_dir=str(TOKENIZER_CACHE_DIR))
        log(f"tokenizer cached at {p}")
        return str(p)
    except Exception as e:
        log(f"WARNING: tokenizer preload failed ({e!r}); subprocesses will load 'gpt2' from the hub")
        return "gpt2"


# ---------------- planning (code only) ----------------

def estimate_segment_tokens(rate):
    if not rate or rate <= 0:
        return FIRST_SEGMENT_TOKENS
    est = int(rate * SEGMENT_HOURS * 3600)
    return int(min(MAX_SEGMENT_TOKENS, max(MIN_SEGMENT_TOKENS, est)))


def summarize_code(chunks):
    """chunks: {name: {"dir","manifest"}} for l-code-* dirs -> per-lang state."""
    per = {}
    total = 0
    for name in sorted(chunks):
        m = chunks[name]["manifest"]
        if m.get("stream") != "code":
            continue
        lang = (m.get("source") or {}).get("config") or "local"
        tok = chunk_tokens(m)
        p = per.setdefault(lang, {"tokens": 0, "docs_seen_total": 0, "exhausted": False, "segments": 0})
        p["tokens"] += tok
        p["segments"] += 1
        if int(m.get("docs_seen_total", 0)) >= p["docs_seen_total"]:
            p["docs_seen_total"] = int(m.get("docs_seen_total", 0))
            p["exhausted"] = (m.get("stop_reason") == "source_exhausted")
        total += tok
    return {"code_tokens": total, "per_lang": per}


def next_code_job(state, segment_tokens, code_langs):
    """Pick the language with the largest remaining quota (not exhausted,
    file present).  Returns None when the code budget is met/exhausted."""
    code = state["code_tokens"]
    if code >= CODE_TARGET_TOKENS:
        return None
    per = state["per_lang"]
    best = None
    for lang, target in CODE_LANGUAGE_TARGETS.items():
        if lang not in code_langs:
            continue
        p = per.get(lang, {"tokens": 0, "docs_seen_total": 0, "exhausted": False, "segments": 0})
        if p["exhausted"]:
            continue
        remaining = target - p["tokens"]
        if remaining > 0 and (best is None or remaining > best[0]):
            best = (remaining, lang, p)
    if best is None:
        return None
    remaining, lang, p = best
    return {"source_key": f"code:{lang}", "lang": lang, "skip_docs": p["docs_seen_total"],
            "segment_cap_tokens": min(remaining, CODE_TARGET_TOKENS - code),
            "desired_tokens": segment_tokens}


def next_segment_dir(prefix, segment_count):
    idx = segment_count + 1
    while True:
        d = WORKING_ROOT / f"{prefix}-{idx}"
        if (d / "manifest.json").exists():
            idx += 1
            continue
        return d  # fresh, or interrupted segment (has progress.json) -> prepare_data resumes it


def build_prepare_command(repo, job, out_dir, code_dir, segment_tokens, tokenizer_arg="gpt2"):
    code_file = resolve_code_file(code_dir, job["lang"])
    if code_file is None:
        raise SystemExit(
            f"code file for {job['lang']} not found in {code_dir}. "
            f"Files there: {sorted(p.name for p in Path(code_dir).iterdir())[:40]}")
    return [sys.executable, str(repo / "l_series" / "prepare_data.py"),
            "--out-dir", str(out_dir), "--stream", "code", "--source-type", "local",
            "--source-config", job["lang"], "--source-path", str(code_file),
            "--block-chars", "8192", "--max-tokens", str(int(segment_tokens)),
            "--tokenizer", tokenizer_arg, "--skip-docs", str(int(job["skip_docs"])),
            "--log-every-seconds", "60", "--progress-every-seconds", "60"]


def run_prepare_command(cmd, env, stall_seconds):
    """Run a tokenize subprocess streaming its output; kill it if it goes
    silent for stall_seconds.  Returns the exit code, or 124 on stall."""
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    q = queue.Queue()

    def _reader():
        try:
            for line in proc.stdout:
                q.put(line)
        except Exception:
            pass
        q.put(None)

    threading.Thread(target=_reader, daemon=True).start()
    last_out = time.monotonic()
    stalled = False
    while True:
        try:
            line = q.get(timeout=1.0)
        except queue.Empty:
            if stall_seconds and time.monotonic() - last_out > stall_seconds:
                stalled = True
                log(f"STALL: no output for {stall_seconds / 60:.0f} min; terminating segment subprocess")
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=15)
                break
            continue
        if line is None:
            break
        sys.stdout.write(line)
        sys.stdout.flush()
        last_out = time.monotonic()
    try:
        rc = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = proc.wait(timeout=30)
    return 124 if stalled else rc


# ---------------- main ----------------

def main():
    log(f"code-only {SCRIPT_VERSION}  input={INPUT_ROOT} working={WORKING_ROOT} scratch={SCRATCH_ROOT}")
    WORKING_ROOT.mkdir(parents=True, exist_ok=True)
    cleanup_working()
    if INPUT_ROOT.exists():
        log("input top-level: " + ", ".join(sorted(p.name for p in INPUT_ROOT.iterdir())))
    log("working top-level (before): " + ", ".join(sorted(p.name for p in WORKING_ROOT.iterdir()))[:500])
    repo = ensure_repo()

    # ---- code source ----
    code_dir = discover_code_dir(INPUT_ROOT)
    code_langs = []
    if code_dir is not None:
        for lang in CODE_LANGUAGE_TARGETS:
            if resolve_code_file(code_dir, lang) is not None:
                code_langs.append(lang)
    if code_dir is None or not code_langs:
        log("lots-of-code source NOT found. Contents of /kaggle/input:\n" + describe_input_tree(INPUT_ROOT))
        raise SystemExit("No Lots of code files found under /kaggle/input. Attach dataset "
                         "zavadskyy/lots-of-code (python.txt, java.txt, js.txt, cpp.txt, go.txt, "
                         "rust.txt, c.txt) or set CODE_DIR_OVERRIDE.")
    missing = [l for l in CODE_LANGUAGE_TARGETS if l not in code_langs]
    log("code source dir: " + str(code_dir))
    log("code files resolved: " + ", ".join(f"{l}={resolve_code_file(code_dir, l).name}" for l in code_langs)
        + (f"  MISSING: {missing}" if missing else ""))
    if missing:
        log(f"WARNING: {missing} not found in the mounted code dir; they will not be generated")

    # ---- zh tail (bundled into the same output dataset) ----
    if INCLUDE_ZH_TAIL:
        tail_in_input = find_tail_dirs([INPUT_ROOT])
        tail_in_working = find_tail_dirs([WORKING_ROOT])
        copy_into_working({k: v["dir"] for k, v in tail_in_input.items() if k not in tail_in_working})
        tail_now = find_tail_dirs([WORKING_ROOT])
        total_tail = tail_total_tokens(tail_now)
        if len(tail_now) != len(TAIL_SEGMENT_NAMES) or total_tail < TAIL_MIN_TOKENS:
            got = ", ".join(f"{k}={chunk_tokens(v['manifest']):,}" for k, v in sorted(tail_now.items())) or "none"
            raise SystemExit(
                f"zh tail incomplete: need {TAIL_SEGMENT_NAMES} totalling >= {TAIL_MIN_TOKENS:,} tokens, "
                f"got [{got}]. Keep the kagglehub-downloaded l-zh-ocsg-16/17 dirs in /kaggle/working, "
                f"attach the l-series-zh-tail dataset, or set INCLUDE_ZH_TAIL=False to generate code only.")
        log("zh tail in working: " + ", ".join(
            f"{k}={chunk_tokens(v['manifest']):,}" for k, v in sorted(tail_now.items()))
            + f"  total={total_tail:,}")
    else:
        total_tail = 0
        log("INCLUDE_ZH_TAIL=False: output will contain code chunks only")

    # ---- previous code chunks: copy back from input (fits easily: <= 4 GB total) ----
    prev_code_in_input = find_chunk_dirs([INPUT_ROOT], ["l-code-"])
    copy_into_working({k: v["dir"] for k, v in prev_code_in_input.items()
                       if not (WORKING_ROOT / k).exists()})
    # interrupted segments (progress.json + shards, no manifest) from input
    for prog in sorted(INPUT_ROOT.rglob("progress.json")):
        d = prog.parent
        if d.name.startswith("l-code-") and not (WORKING_ROOT / d.name).exists() \
                and not (d / "manifest.json").exists() and any(d.glob("shard-*.bin")):
            log(f"copying interrupted segment {d.name} into working ...")
            shutil.copytree(d, WORKING_ROOT / d.name)

    state = summarize_code(find_chunk_dirs([INPUT_ROOT, WORKING_ROOT], ["l-code-"]))
    log(f"working free={working_free_bytes() / 1e9:.2f} GB used={working_used_bytes() / 1e9:.2f} GB "
        f"(quota {WORKING_QUOTA_BYTES / 1e9:.0f} GB, reserve {DISK_RESERVE_BYTES / 1e9:.1f} GB)")
    log(f"cumulative: code={state['code_tokens']:,}/{CODE_TARGET_TOKENS:,}  tail={total_tail:,}")
    for lang in CODE_LANGUAGE_TARGETS:
        p = state["per_lang"].get(lang)
        if p:
            log(f"  code:{lang}: tokens={p['tokens']:,}/{CODE_LANGUAGE_TARGETS[lang]:,} "
                f"docs_seen_total={p['docs_seen_total']:,} segments={p['segments']} exhausted={p['exhausted']}")

    tokenizer_arg = resolve_tokenizer()

    rates = {}
    start = time.monotonic()
    budget_sec = SESSION_BUDGET_MINUTES * 60
    stall_sec = STALL_TIMEOUT_MINUTES * 60
    env = dict(os.environ, TOKENIZERS_PARALLELISM="true")
    env["HF_HUB_DISABLE_XET"] = "1"
    env.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

    while True:
        state = summarize_code(find_chunk_dirs([INPUT_ROOT, WORKING_ROOT], ["l-code-"]))
        elapsed = time.monotonic() - start
        if elapsed >= budget_sec:
            log(f"session budget {SESSION_BUDGET_MINUTES} min reached; stopping before a new segment")
            break
        job = next_code_job(state, FIRST_SEGMENT_TOKENS, code_langs)
        if job is None:
            log("code budget satisfied (or all reachable code files exhausted)")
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
        seg_tokens = min(seg_tokens, job["segment_cap_tokens"]) \
            if job["segment_cap_tokens"] >= MIN_SEGMENT_TOKENS else job["segment_cap_tokens"]
        seg_tokens = cap_segment_by_disk(seg_tokens)
        if seg_tokens <= 0:
            log(f"working disk nearly full (free {working_free_bytes() / 1e9:.2f} GB, reserve "
                f"{DISK_RESERVE_BYTES / 1e9:.1f} GB); stopping before a new segment. "
                f"Save Version NOW, then next session attach the dataset and rerun this cell.")
            break
        lang = job["lang"]
        prefix = CODE_PREFIX_MAP.get(lang, "l-code-" + re.sub(r"[^a-z0-9]+", "-", lang.lower()).strip("-"))
        out_dir = next_segment_dir(prefix, state["per_lang"].get(lang, {}).get("segments", 0))
        log(f"segment job={job['source_key']} tokens={seg_tokens:,} -> {out_dir}")
        cmd = build_prepare_command(repo, job, out_dir, code_dir, seg_tokens, tokenizer_arg)
        log("CMD: " + " ".join(cmd))
        t0 = time.monotonic()
        try:
            rc = run_prepare_command(cmd, env, stall_sec)
        except KeyboardInterrupt:
            log("interrupted during segment; its progress.json is in the output dir. "
                "Re-run this same cell to resume, or Save Version now.")
            cleanup_working()
            return
        dur = max(1e-9, time.monotonic() - t0)
        mf = out_dir / "manifest.json"
        if rc != 0 or not mf.exists():
            cleanup_working()
            if rc == 124:
                log("ERROR: segment stalled (no output) and was terminated. Save Version NOW to keep "
                    "its progress.json/shards, then rerun this same cell to resume the segment.")
            else:
                log(f"ERROR: segment failed (rc={rc}, manifest exists={mf.exists()}). "
                    f"Save Version to keep partial progress, fix the error above, and rerun.")
            return
        m = json.loads(mf.read_text(encoding="utf-8"))
        this_run = int(m.get("tokens_written_this_run", 0))
        if this_run > 0:
            rates[job["source_key"]] = this_run / dur
        log(f"segment done: tokens_this_run={this_run:,} docs_seen_total={m.get('docs_seen_total')} "
            f"stop={m.get('stop_reason')} rate={this_run / dur:,.0f} tok/s "
            f"working_free={working_free_bytes() / 1e9:.2f}GB")
        log(">>> If you stop here: Save Version NOW (NEW dataset 'l-series-code-v1'), then next "
            "session attach it and run this same cell again.")

    cleanup_working()
    state = summarize_code(find_chunk_dirs([INPUT_ROOT, WORKING_ROOT], ["l-code-"]))
    tail_now = find_tail_dirs([WORKING_ROOT]) if INCLUDE_ZH_TAIL else {}
    log("final cumulative state:")
    log(f"  code={state['code_tokens']:,}/{CODE_TARGET_TOKENS:,}  tail={tail_total_tokens(tail_now):,}")
    for lang in CODE_LANGUAGE_TARGETS:
        p = state["per_lang"].get(lang)
        if p:
            log(f"  code:{lang}: tokens={p['tokens']:,}/{CODE_LANGUAGE_TARGETS[lang]:,} "
                f"segments={p['segments']} exhausted={p['exhausted']}")
    top = sorted(p.name for p in WORKING_ROOT.iterdir())
    log("working top-level (saved dataset will contain ONLY these dirs): " + ", ".join(top))
    stray = [n for n in top if not (n.startswith("l-code-") or n in TAIL_SEGMENT_NAMES)]
    if stray:
        log(f"WARNING: unexpected entries in working: {stray} (remove before Save Version)")
    log("SAVE VERSION now (Quick Save, NOT Save & Run All) -> NEW dataset 'l-series-code-v1' "
        "(contains tail dirs + l-code-* dirs). Do NOT save as a New Version of an existing dataset.")


if __name__ == "__main__":
    main()
