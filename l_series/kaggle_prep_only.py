"""Kaggle: generate the L-series corpus dataset (zh (+en) + code).

Paste THE WHOLE FILE over the default cell in a CPU notebook, attach the
Plaintext Wikipedia (Chinese), FineWeb-Edu and Lots of code datasets,
turn Internet=On, and run it.

Output cleanliness: the repo clone and the tokenizer cache live in /tmp
(scratch, never saved), so /kaggle/working contains ONLY the generated
l-* chunk dirs -- Save Version turns that into a clean dataset with no
repository mixed in.  At startup, chunk dirs from a previously saved
dataset attached as input are copied back into /kaggle/working first
(Kaggle dataset versions snapshot /kaggle/working only), so each new
version accumulates all chunks.  Never rename/reorder chunk dirs.

Generation order (resumable segments, manifest = resume cursor):
  1. zh wiki   -- tokenize the mounted Chinese Wikipedia .txt shards
  2. en        -- OPTIONAL (default off): convert mounted FineWeb-Edu .npy
                  shards to .bin chunks.  Training reads the mounted .npy
                  directly, so converting only duplicates 12.6 GB into the
                  dataset and eats the 20 GB working quota -- leave off
                  unless you specifically need en .bin chunks.
  3. zh ocsg / code -- interleaved: stream-tokenize OpenCSG Chinese from HF,
                  and tokenize code from the mounted Lots of code .txt files

Disk guard: /kaggle/working is capped at ~20 GB.  Before every segment the
script checks free space AND bytes already used in working, shrinks the
segment to fit both (keeping a reserve), or stops cleanly with a Save
Version prompt -- it never fills the disk mid-segment.  A stall watchdog
also kills a tokenize subprocess that prints nothing for
STALL_TIMEOUT_MINUTES (e.g. wedged HF download).

FORCE_GPT2 defaults to True (gate prints measured tok/han=2.523 but
proceeds, matching the pre-tokenized English).  Only CONFIG needs editing.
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
SESSION_BUDGET_MINUTES = 600        # stop launching new segments after this
FIRST_SEGMENT_TOKENS = 100_000_000  # first segment per source (later sized by measured rate)
SEGMENT_HOURS = 4.0                 # target duration of later segments
MIN_SEGMENT_TOKENS = 10_000_000
MAX_SEGMENT_TOKENS = 500_000_000    # per segment (1 GB of .bin) -- frequent save points
STALL_TIMEOUT_MINUTES = 10          # terminate a tokenize subprocess after this silence
DISK_RESERVE_BYTES = 1_500_000_000  # keep this much /kaggle/working space free, always
WORKING_QUOTA_BYTES = 19_000_000_000  # assumed Kaggle working cap (~20 GB); used-bytes guard uses this too
COPY_BACK_HEADROOM_BYTES = 4_000_000_000  # generation room kept free when copying previous chunks back
SCRIPT_VERSION = "2027-01-01-r6"    # printed at startup so logs prove which version ran
INCLUDE_EN_IN_DATASET = False       # True = also convert en .npy shards into dataset .bin chunks (12.6 GB!)
TOKENIZER_GATE_TOK_PER_HAN = 1.6    # measured GPT-2 = 2.523 (see README section 2)
FORCE_GPT2 = True                   # True = proceed with GPT-2 despite the gate
EXPECTED_MIN_ZH_TOKENS = 9_708_752_526  # fail fast if scanned zh is below this (main body not attached); set 0 ONLY to intentionally regenerate zh from scratch
WIKI_DIR_OVERRIDE = ""              # e.g. "/kaggle/input/datasets/ffatty/plaintext-wikipedia-full-chinese"
EN_DIR_OVERRIDE = ""                # e.g. "/kaggle/input/datasets/namanchanana/fineweb"
CODE_DIR_OVERRIDE = ""              # e.g. "/kaggle/input/datasets/zavadskyy/lots-of-code"
# ======================================================

REPO_URL = "https://github.com/tryoooooofff/EEA-api.git"
REPO_BRANCH = "arena/242d2736-eea-api"
ZH_TARGET_TOKENS = 9_900_000_000
EN_TARGET_TOKENS = 6_300_000_000
CODE_TARGET_TOKENS = 1_800_000_000
ZH_HF_REPO = "opencsg/chinese-fineweb-edu"
# Highest remaining language is filled first; per-language targets exceed the
# 1.8B total cap so shortfalls (e.g. Lots of code's small python.txt) are
# backfilled by languages with large files (js/cpp/go/c).
CODE_LANGUAGE_TARGETS = {
    "Python": 600_000_000, "Java": 300_000_000, "JavaScript": 500_000_000,
    "C++": 300_000_000, "Go": 250_000_000, "Rust": 150_000_000, "C": 250_000_000,
}
CODE_FILE_MAP = {  # Lots of code (zavadskyy/lots-of-code) per-language .txt files
    "Python": "python.txt", "Java": "java.txt", "JavaScript": "js.txt",
    "C++": "cpp.txt", "Go": "go.txt", "Rust": "rust.txt", "C": "c.txt",
}
CODE_PREFIX_MAP = {  # explicit segment prefixes (C and C++ would otherwise collide as "l-code-c")
    "Python": "l-code-python", "Java": "l-code-java", "JavaScript": "l-code-js",
    "C++": "l-code-cpp", "Go": "l-code-go", "Rust": "l-code-rust", "C": "l-code-c",
}
CODE_STEM_ALIASES = {  # tolerated filename stems per language (case-insensitive)
    "JavaScript": ("js", "javascript"), "C++": ("cpp", "c++", "cplusplus", "cplus"),
    "Python": ("python", "py"), "Java": ("java",), "Go": ("go", "golang"),
    "Rust": ("rust", "rs"), "C": ("c",),
}
# All Lots of code language stems (per its dataset description): used to keep
# the code dir from ever being mistaken for the Chinese wiki text source.
CODE_STEMS_ALL = {
    "abap", "actionscript", "ada", "assembly", "c", "clojure", "cobol", "code",
    "cpp", "crystal", "csharp", "css", "cuda", "d", "dart", "delphi", "erlang",
    "fortran", "go", "haskell", "html", "java", "js", "julia", "lua", "matlab",
    "perl", "php", "prolog", "python", "r", "ruby", "rust", "sas", "scala",
    "shell", "tex", "vbnet", "xml", "coffeescript", "lisp",
}
EN_SHARD_TOKENS = 25_000_000
INPUT_ROOT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
WORKING_ROOT = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
SCRATCH_ROOT = Path(os.environ.get("KAGGLE_SCRATCH_DIR", "/tmp"))  # not saved to output
REPO_CLONE_DEST = SCRATCH_ROOT / "EEA-api"
TOKENIZER_CACHE_DIR = SCRATCH_ROOT / "hf-cache"
HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

# Force plain-HTTP HF downloads (Xet hangs behind Kaggle's proxy).
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")


def log(*a):
    print("[prep-only]", *a, flush=True)


# ---------------- repo bootstrap (into /tmp scratch, keeps output clean) ----------------

def _is_repo(p):
    p = Path(p)
    return (p / "l_series" / "prepare_data.py").exists() and (p / "l_series" / "train.py").exists()


def ensure_repo():
    # EEA_API_DIR is the only override (local dev).  On Kaggle we always make a
    # FRESH clone in scratch: reusing a stale clone (e.g. one left in working
    # by an older run) can silently run outdated prepare_data code, and a
    # shallow `git pull --ff-only` may fail without anyone noticing.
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


# ---------------- existing chunks (deduped by segment dir name) ----------------

def _under_any(path, dirs):
    for d in dirs:
        try:
            path.relative_to(d)
            return True
        except ValueError:
            continue
    return False


def scan_chunks(roots):
    """Find prepare_data output chunks under roots.  The same segment name
    found under several roots (attached dataset + its copy in working) is
    counted once -- the later root wins."""
    best = {}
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
            best[mf.parent.name] = {"dir": mf.parent, "manifest": data}
    chunks = list(best.values())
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


def check_expected_zh(state):
    """Fail fast when the zh main body is not attached/scanned.

    A previous 12h run silently regenerated zh_wiki from scratch (line-mode
    inferior duplicate) because the main-body notebook output was not among
    the scanned inputs in that session.  When EXPECTED_MIN_ZH_TOKENS > 0,
    refuse to generate anything until the scanned zh total reaches it."""
    if EXPECTED_MIN_ZH_TOKENS > 0 and state["zh_tokens"] < EXPECTED_MIN_ZH_TOKENS:
        raise SystemExit(
            f"zh main body not found: scanned zh={state['zh_tokens']:,} < expected "
            f"{EXPECTED_MIN_ZH_TOKENS:,}. Attach the pre-training-meterial-generation notebook "
            f"output (and the zh-tail dataset) under Input, or set EXPECTED_MIN_ZH_TOKENS=0 "
            f"only if you intentionally want to regenerate zh from scratch.")


# ---------------- disk guard + copy-back of previous chunks ----------------

def working_free_bytes():
    WORKING_ROOT.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(WORKING_ROOT).free


def working_used_bytes():
    """Bytes currently inside /kaggle/working (chunk dirs are few-file dirs,
    so this walk is cheap).  Second input to the disk guard: even if the
    filesystem's free-space number does not reflect Kaggle's ~20 GB working
    quota, the used-bytes side still stops us before ENOSPC."""
    if not WORKING_ROOT.exists():
        return 0
    return _dir_size_bytes(WORKING_ROOT)


def cap_segment_by_disk(seg_tokens):
    """Shrink a segment so its .bin output fits BOTH the filesystem free
    space and the assumed working quota (minus DISK_RESERVE_BYTES).
    Returns 0 when not even a minimum segment fits."""
    by_free = max(0, working_free_bytes() - DISK_RESERVE_BYTES) // 2
    by_quota = max(0, WORKING_QUOTA_BYTES - working_used_bytes() - DISK_RESERVE_BYTES) // 2
    alloc_tokens = min(by_free, by_quota)
    if seg_tokens <= alloc_tokens:
        return seg_tokens
    capped = (alloc_tokens // 10_000_000) * 10_000_000
    return capped if capped >= MIN_SEGMENT_TOKENS else 0


def _dir_size_bytes(path):
    total = 0
    for f in Path(path).rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def copy_back_previous_chunks(input_chunks):
    """Copy previous-session chunk dirs from the attached dataset into
    /kaggle/working, so the next Save Version snapshot contains old + new
    chunks (Kaggle snapshots working only, attached inputs are not merged).

    All-or-nothing: if ALL previous dirs fit together with headroom kept
    free for new generation, everything is copied and the next
    Save Version accumulates one dataset.  Otherwise NOTHING is copied
    (partial copies would fill working and leave the disk guard stopping
    generation at zero segments) and incomplete=True is returned; resume
    cursors still come from the attached manifests, generation proceeds into
    the empty working, and this run's output is saved as a NEW dataset.
    Also carries interrupted segment dirs (l-* with progress.json but no
    manifest) when copying does happen.
    Returns (copied_dirs, incomplete)."""
    copied = []
    incomplete = False
    free0 = working_free_bytes()          # baselines BEFORE copying starts
    used0 = working_used_bytes()
    queue = [(c["dir"], "chunk") for c in input_chunks]
    # interrupted segments from the attached dataset (no manifest yet)
    have = {p.name for p, _ in queue}
    for prog in sorted(INPUT_ROOT.rglob("progress.json")):
        d = prog.parent
        if d.name.startswith("l-") and d.name not in have and not (d / "manifest.json").exists() \
                and any(d.glob("shard-*.bin")):
            queue.append((d, "interrupted"))
            have.add(d.name)
    todo = [(d, kind, _dir_size_bytes(d)) for d, kind in queue
            if not (WORKING_ROOT / d.name).exists()]
    total = sum(s for _, _, s in todo)
    budget = min(max(0, free0 - DISK_RESERVE_BYTES),
                 max(0, WORKING_QUOTA_BYTES - DISK_RESERVE_BYTES - used0)) \
        - COPY_BACK_HEADROOM_BYTES
    if todo and total > max(0, budget):
        log(f"WARNING: previous chunks total {total / 1e9:.2f} GB do not fit in working with "
            f"{COPY_BACK_HEADROOM_BYTES / 1e9:.0f} GB generation headroom kept "
            f"(free={free0 / 1e9:.2f} GB used={used0 / 1e9:.2f} GB quota={WORKING_QUOTA_BYTES / 1e9:.0f} GB). "
            f"Copying NOTHING back: previous chunks stay in the attached dataset, resume cursors are "
            f"read from its manifests, and this run's new segments must be saved as a NEW dataset.")
        return [], True
    copied_bytes = 0
    for src_dir, kind, size in todo:
        dest = WORKING_ROOT / src_dir.name
        log(f"copying previous {kind} {src_dir.name} ({size / 1e9:.2f} GB) into working ...")
        shutil.copytree(src_dir, dest)
        copied.append(dest)
        copied_bytes += size
    if copied:
        log(f"copied back {len(copied)} previous dir(s), {copied_bytes / 1e9:.2f} GB total")
    return copied, incomplete


def cleanup_working():
    """Remove anything in /kaggle/working that is not an l-* chunk dir
    (legacy repo clone / tokenizer cache from older runs), so the saved
    dataset is clean.  New clones/caches live in /tmp and never land here."""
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


def discover_wiki_dir(input_root, chunk_dirs, exclude_dirs=()):
    if WIKI_DIR_OVERRIDE:
        return Path(WIKI_DIR_OVERRIDE)
    if not Path(input_root).exists():
        return None
    exclude = list(chunk_dirs) + list(exclude_dirs)
    code_filenames = set(CODE_FILE_MAP.values())
    by_top = {}
    for f in input_root.rglob("*"):
        if not f.is_file() or _under_any(f.parent, exclude):
            continue
        if f.name.lower() in code_filenames or f.stem.lower() in CODE_STEMS_ALL:
            continue  # Lots of code per-language files are not wiki text (any case/alias)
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


def discover_code_dir(input_root, chunk_dirs):
    """Mounted Lots of code dir: parent containing the per-language .txt files.
    Case-insensitive stem matching (python.txt / Python.TXT / js.txt all count)."""
    if CODE_DIR_OVERRIDE:
        return Path(CODE_DIR_OVERRIDE)
    if not Path(input_root).exists():
        return None
    wanted = set()
    for stems in CODE_STEM_ALIASES.values():
        wanted.update(stems)
    matched = {}  # parent -> [set of stems, total bytes]
    for f in input_root.rglob("*.txt"):
        stem = f.stem.lower()
        if stem not in wanted or _under_any(f.parent, chunk_dirs):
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


# ---------------- planning ----------------

def estimate_segment_tokens(rate):
    if not rate or rate <= 0:
        return FIRST_SEGMENT_TOKENS
    est = int(rate * SEGMENT_HOURS * 3600)
    return int(min(MAX_SEGMENT_TOKENS, max(MIN_SEGMENT_TOKENS, est)))


def _next_code_job(state, segment_tokens, code_available=True, code_langs=None):
    if not code_available:
        return None
    code = state["code_tokens"]
    per = state["per_source"]

    def src(key):
        return per.get(key, {"tokens": 0, "docs_seen_total": 0, "exhausted": False, "segments": 0})

    best = None
    for lang, target in CODE_LANGUAGE_TARGETS.items():
        if code_langs is not None and lang not in code_langs:
            continue  # file for this language was not found in the mounted code dir
        p = src(f"code:{lang}")
        if p["exhausted"]:
            continue
        remaining = target - p["tokens"]
        if remaining > 0 and (best is None or remaining > best[0]):
            best = (remaining, lang, p)
    if best is None:
        return None
    remaining, lang, p = best
    return {"source_key": f"code:{lang}", "stream": "code", "source_type": "local", "lang": lang,
            "prefix": CODE_PREFIX_MAP.get(
                lang, "l-code-" + re.sub(r"[^a-z0-9]+", "-", lang.lower()).strip("-")),
            "skip_docs": p["docs_seen_total"],
            "segment_cap_tokens": min(remaining, CODE_TARGET_TOKENS - code),
            "desired_tokens": segment_tokens}


def plan_next(state, segment_tokens, en_available=True, code_available=True, code_langs=None):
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
    code_job = _next_code_job(state, segment_tokens, code_available, code_langs) if state["code_tokens"] < CODE_TARGET_TOKENS else None
    if ocsg_active and code_job is not None:
        code_segments = sum(p["segments"] for k, p in per.items() if k.startswith("code:"))
        if ocsg["segments"] > code_segments:
            return code_job  # interleave so code appears in the dataset early
    if ocsg_active:
        return {"source_key": "zh_ocsg", "stream": "zh", "source_type": "hf", "lang": None,
                "prefix": "l-zh-ocsg", "skip_docs": ocsg["docs_seen_total"],
                "segment_cap_tokens": ZH_TARGET_TOKENS - zh, "desired_tokens": segment_tokens}
    return code_job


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


def tokenizer_gate(repo, wiki_dir, tokenizer_arg="gpt2"):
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
    tok, _eos = prepmod.load_tokenizer(tokenizer_arg)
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
        return d  # fresh, or interrupted segment -> prepare_data resumes it


def build_prepare_command(repo, job, out_dir, wiki_dir, code_dir, segment_tokens, tokenizer_arg="gpt2"):
    cmd = [sys.executable, str(repo / "l_series" / "prepare_data.py"),
           "--out-dir", str(out_dir), "--stream", job["stream"],
           "--source-type", job["source_type"], "--max-tokens", str(int(segment_tokens)),
           "--tokenizer", tokenizer_arg, "--skip-docs", str(int(job["skip_docs"])),
           "--log-every-seconds", "60", "--progress-every-seconds", "60"]
    if job["stream"] == "code":
        code_file = resolve_code_file(code_dir, job["lang"])
        if code_file is None:
            raise SystemExit(
                f"code file for {job['lang']} not found in {code_dir}. "
                f"Files there: {sorted(p.name for p in Path(code_dir).iterdir())[:40]}")
        cmd += ["--source-config", job["lang"], "--block-chars", "8192",
                "--source-path", str(code_file)]
    elif job["source_type"] == "local":
        cmd += ["--source-path", str(wiki_dir)]
    elif job["stream"] == "zh":
        cmd += ["--source-repo", ZH_HF_REPO]
    return cmd


def run_prepare_command(cmd, env, stall_seconds):
    """Run a tokenize subprocess streaming its output; kill it if it goes
    silent for stall_seconds (e.g. an HF download wedged behind the proxy).
    Returns the exit code, or 124 on stall."""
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
            continue  # poll again (also drains queue after process exit)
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


def run_en_segment(repo, job, out_dir, en_dir, seg_tokens):
    """Convert mounted FineWeb-Edu shards (.npy/.bin) to .bin chunks.

    The resume cursor is a global token offset (job["skip_docs"] = tokens
    already converted): TokenStream concatenates the mounted shards in
    order (the val shard is excluded by name) and we copy out the next
    slice.  Deterministic, so rewriting an interrupted segment is safe.
    Only runs when INCLUDE_EN_IN_DATASET=True."""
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
    log(f"prep-only {SCRIPT_VERSION}  input={INPUT_ROOT} working={WORKING_ROOT} scratch={SCRATCH_ROOT}")
    if INPUT_ROOT.exists():
        log("input top-level: " + ", ".join(sorted(p.name for p in INPUT_ROOT.iterdir())))
    WORKING_ROOT.mkdir(parents=True, exist_ok=True)
    if WORKING_ROOT.exists():
        log("working top-level (before): " + ", ".join(sorted(p.name for p in WORKING_ROOT.iterdir()))[:500])
    repo = ensure_repo()

    # Copy previous-session chunks into working so the next saved dataset
    # version accumulates instead of replacing (Kaggle snapshots working only).
    _copied, copy_incomplete = copy_back_previous_chunks(scan_chunks([INPUT_ROOT]))
    chunks = scan_chunks([INPUT_ROOT, WORKING_ROOT])
    chunk_dirs = [c["dir"] for c in chunks]
    code_dir = discover_code_dir(INPUT_ROOT, chunk_dirs)
    wiki_dir = discover_wiki_dir(INPUT_ROOT, chunk_dirs, exclude_dirs=[code_dir] if code_dir else [])
    en_dir = discover_en_dir(INPUT_ROOT, chunk_dirs)
    code_langs = []
    if code_dir is not None:
        for lang in CODE_LANGUAGE_TARGETS:
            f = resolve_code_file(code_dir, lang)
            if f is not None:
                code_langs.append(lang)
        log(f"code files resolved: " + ", ".join(
            f"{lang}={resolve_code_file(code_dir, lang).name}" for lang in code_langs)
            + ("" if len(code_langs) == len(CODE_LANGUAGE_TARGETS)
               else f"  MISSING: {[l for l in CODE_LANGUAGE_TARGETS if l not in code_langs]}"))
    log(f"wiki source dir: {wiki_dir}")
    log(f"en source dir: {en_dir}")
    log(f"code source dir: {code_dir}")
    log(f"working free={working_free_bytes() / 1e9:.2f} GB used={working_used_bytes() / 1e9:.2f} GB "
        f"(quota {WORKING_QUOTA_BYTES / 1e9:.0f} GB, reserve {DISK_RESERVE_BYTES / 1e9:.1f} GB)")
    state = summarize_chunks(chunks)
    print_state(state)
    check_expected_zh(state)

    tokenizer_arg = resolve_tokenizer()

    wiki_state = state["per_source"].get("zh_wiki")
    if not (wiki_state and wiki_state["exhausted"]):
        if wiki_dir is None:
            log("wiki source NOT found. Contents of /kaggle/input:\n" + describe_input_tree(INPUT_ROOT))
            raise SystemExit("No Chinese Wikipedia text source found under /kaggle/input "
                             "(see tree above). Attach the Plaintext Wikipedia (Chinese) dataset, "
                             "or set WIKI_DIR_OVERRIDE.")
        tokenizer_gate(repo, wiki_dir, tokenizer_arg)
    en_generation = en_dir is not None and INCLUDE_EN_IN_DATASET
    if INCLUDE_EN_IN_DATASET and en_dir is None and state["en_tokens"] < EN_TARGET_TOKENS:
        log("WARNING: no English FineWeb-Edu shards mounted; this run will generate zh+code only. "
            "Attach dataset namanchanana/fineweb to include en.")
    if en_dir is not None and not INCLUDE_EN_IN_DATASET:
        log("en conversion into the dataset is OFF (INCLUDE_EN_IN_DATASET=False): training will read "
            "the mounted FineWeb-Edu .npy shards directly, saving 12.6 GB of working quota.")
    if code_dir is None and state["code_tokens"] < CODE_TARGET_TOKENS:
        log("WARNING: no Lots of code dataset mounted; this run will generate zh only. "
            "Attach dataset zavadskyy/lots-of-code to include code.")

    rates = {}
    start = time.monotonic()
    budget_sec = SESSION_BUDGET_MINUTES * 60
    stall_sec = STALL_TIMEOUT_MINUTES * 60
    env = dict(os.environ, TOKENIZERS_PARALLELISM="true")
    env["HF_HUB_DISABLE_XET"] = "1"  # Xet hangs behind Kaggle's proxy; force HTTP
    env.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    while True:
        chunks = scan_chunks([INPUT_ROOT, WORKING_ROOT])
        state = summarize_chunks(chunks)
        elapsed = time.monotonic() - start
        if elapsed >= budget_sec:
            log(f"session budget {SESSION_BUDGET_MINUTES} min reached; stopping before a new segment")
            break
        job = plan_next(state, FIRST_SEGMENT_TOKENS, en_available=en_generation,
                        code_available=bool(code_langs), code_langs=code_langs or None)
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
        seg_tokens = cap_segment_by_disk(seg_tokens)
        if seg_tokens <= 0:
            log(f"working disk nearly full (free {working_free_bytes() / 1e9:.2f} GB, reserve "
                f"{DISK_RESERVE_BYTES / 1e9:.1f} GB); stopping before a new segment. "
                f"Save Version NOW, then in the next session attach the dataset and rerun this cell.")
            break
        out_dir = next_segment_dir(job["prefix"], state["per_source"].get(job["source_key"], {}).get("segments", 0))
        log(f"segment job={job['source_key']} tokens={seg_tokens:,} -> {out_dir}")
        t0 = time.monotonic()
        if job["stream"] == "en":
            this_count = run_en_segment(repo, job, out_dir, en_dir, seg_tokens)
            rc = 0 if (out_dir / "manifest.json").exists() else 1
            log(f"en conversion: tokens={this_count:,}")
        else:
            cmd = build_prepare_command(repo, job, out_dir, wiki_dir, code_dir, seg_tokens, tokenizer_arg)
            log("CMD: " + " ".join(cmd))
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
        log(">>> If you stop here: Save Version NOW (first time create private dataset "
            "'l-series-data-v1'), then attach it next session and run this same code again.")
    cleanup_working()
    log("final cumulative state:")
    print_state(summarize_chunks(scan_chunks([INPUT_ROOT, WORKING_ROOT])))
    log("working top-level (saved dataset will contain only these chunk dirs): "
        + ", ".join(sorted(p.name for p in WORKING_ROOT.iterdir())))
    if copy_incomplete:
        log("WARNING: copy-back was incomplete (working quota) -- cumulative state above includes chunks "
            "that exist ONLY in the attached dataset. Save this run's output as a NEW dataset.")
    log("SAVE VERSION now (create/update dataset 'l-series-data-v1') before ending the session.")


if __name__ == "__main__":
    main()
