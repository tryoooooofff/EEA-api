"""Prepare one tokenized corpus chunk for L-series step-1 pretraining.

One invocation processes ONE source into ONE logical stream (``zh`` or
``code``; English FineWeb-Edu arrives pre-tokenized as GPT-2 uint16 shards
and needs no preparation -- point ``train.py --en-dir`` straight at it).

Output: ``shard-00000.bin`` ... raw uint16-LE token files (25M tokens each
by default), plus ``manifest.json`` (source, docs consumed, tokens written,
shard list) and a periodically rewritten ``progress.json``.

Resumability (a 4-CPU Kaggle session is <12h; a full chunk can take longer):
- ``progress.json`` is rewritten atomically every --progress-every-docs
  successfully processed docs and records how many source records were seen
  and how many tokens are durably in the shard files.
- Re-running the same command with the same --out-dir resumes: already-seen
  source records are skipped (for HF streaming sources they are re-iterated,
  which re-downloads them -- wasteful but correct) and shard files are
  truncated back to the progress checkpoint before appending, so a kill
  mid-write cannot duplicate tokens.
- Across Kaggle sessions: end a session with Save Version, attach the
  output as a dataset next session, and pass --init-from-dir <previous
  output dir> --out-dir <new working dir> with the same source arguments.
  Existing shards + progress.json are copied over, then appending resumes.
- Alternatively keep chunks in *separate* output dirs and pass every chunk
  dir to train.py (--zh-dir may be repeated); use manifest ``docs_seen_total``
  as the next chunk's --skip-docs for the same source.

Tokenization: GPT-2 BPE (``tokenizers``), ``<|endoftext|>`` (50256) appended
after every document.  Encoded with ``encode_batch`` to use all CPU cores.

Sources supported:
- --source-type local: a file or a directory tree of .txt / .txt.gz /
  .jsonl / .parquet files (recursive).  Text field is auto-picked from the
  row (text/content/body/...); for .txt.gz it auto-detects the
  title/body/blank-line triple format used by PlainTextWikipedia shards.
- --source-type hf: ``datasets.load_dataset(repo[, config], split=...,
  streaming=True)``; same text-field auto-pick.  E.g.
  opencsg/chinese-fineweb-edu (zh), HuggingFaceTB/stack-edu (code, one
  language config per invocation, e.g. --source-config Python).
"""

import argparse
import array
import gzip
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

EOS_TOKEN = "<|endoftext|>"
TEXT_FIELDS = ("text", "content", "body", "article", "code", "src", "source_code")


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_tokenizer(name_or_path: str):
    try:
        from tokenizers import Tokenizer
    except Exception as e:
        raise SystemExit("prepare_data needs the `tokenizers` package: pip install tokenizers") from e
    tok = None
    if os.path.isfile(name_or_path):
        tok = Tokenizer.from_file(name_or_path)
    else:
        try:
            tok = Tokenizer.from_pretrained(name_or_path)
        except Exception:
            from huggingface_hub import hf_hub_download
            repo = "openai-community/gpt2" if name_or_path == "gpt2" else name_or_path
            path = hf_hub_download(repo_id=repo, filename="tokenizer.json")
            tok = Tokenizer.from_file(path)
    eos_id = tok.token_to_id(EOS_TOKEN)
    if eos_id is None:
        print(f"[prepare] WARNING: {EOS_TOKEN} not in tokenizer vocab; using 50256", flush=True)
        eos_id = 50256
    return tok, eos_id


def pick_text(row, stream):
    if isinstance(row, bytes):
        return row.decode("utf-8", errors="ignore")
    if isinstance(row, str):
        return row
    if isinstance(row, dict):
        fields = TEXT_FIELDS if stream != "code" else ("content", "text", "code", "src", "source_code")
        for f in fields:
            v = row.get(f)
            if isinstance(v, bytes):
                v = v.decode("utf-8", errors="ignore")
            if isinstance(v, str) and v.strip():
                title = row.get("title") if stream == "zh" and f == "text" else None
                if isinstance(title, str) and title.strip() and title.strip() not in v:
                    return title.strip() + "\n" + v
                return v
    return None


# ---------------- local file iterators ----------------

def _iter_txt_file(path: Path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            yield line.rstrip("\r\n")


def _iter_txt_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        it = iter(f)
        first = []
        for _ in range(3):
            try:
                first.append(next(it))
            except StopIteration:
                break
        if len(first) < 3:
            for line in first:
                yield line.rstrip("\r\n")
            return
        if first[2].strip() == "":
            # PlainTextWikipedia format: title / body / blank, repeated.
            yield first[0].rstrip("\r\n") + "\n" + first[1].rstrip("\r\n")
            while True:
                try:
                    title = next(it)
                except StopIteration:
                    return
                try:
                    body = next(it)
                except StopIteration:
                    body = ""
                try:
                    next(it)  # blank separator
                except StopIteration:
                    pass
                yield title.rstrip("\r\n") + "\n" + body.rstrip("\r\n")
        else:
            for line in first:
                yield line.rstrip("\r\n")
            for line in it:
                yield line.rstrip("\r\n")


def _iter_jsonl_file(path: Path, stream):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                yield line
                continue
            text = pick_text(row, stream)
            if text is not None:
                yield text


def _iter_parquet_file(path: Path, stream):
    try:
        import pyarrow.parquet as pq
    except Exception as e:
        raise RuntimeError(f"pyarrow required to read .parquet ({path}): pip install pyarrow") from e
    pf = pq.ParquetFile(str(path))
    for batch in pf.iter_batches(batch_size=512):
        for row in batch.to_pylist():
            text = pick_text(row, stream)
            if text is not None:
                yield text


def discover_local_files(source_path: str):
    p = Path(source_path)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"--source-path not found: {p}")
    exts = (".txt", ".jsonl", ".parquet")
    files = []
    for f in sorted(p.rglob("*")):
        if not f.is_file():
            continue
        if f.name.lower().endswith(".txt.gz") or f.suffix.lower() in exts:
            files.append(f)
    if not files:
        raise FileNotFoundError(f"no .txt/.txt.gz/.jsonl/.parquet files under {p}")
    # Kaggle PlainTextWikipedia packages ship the same articles twice: plain
    # .txt shards PLUS an articles.parquet repack.  When plaintext shards are
    # present, drop the .parquet copies so articles enter the stream once.
    has_txt = any(f.name.lower().endswith((".txt", ".txt.gz")) for f in files)
    if has_txt:
        files = [f for f in files if f.suffix.lower() != ".parquet"]
    return files


def iter_local_records(source_path: str, stream):
    for f in discover_local_files(source_path):
        if f.name.lower().endswith(".txt.gz"):
            yield from _iter_txt_gz(f)
        elif f.suffix.lower() == ".parquet":
            yield from _iter_parquet_file(f, stream)
        elif f.suffix.lower() == ".jsonl":
            yield from _iter_jsonl_file(f, stream)
        else:
            yield from _iter_txt_file(f)


def iter_hf_records(repo, config, split, stream):
    try:
        from datasets import load_dataset
    except Exception as e:
        raise RuntimeError("HF source needs `datasets`: pip install datasets huggingface_hub") from e
    kwargs = {"split": split, "streaming": True}
    if config:
        ds = load_dataset(repo, config, **kwargs)
    else:
        ds = load_dataset(repo, **kwargs)
    for row in ds:
        text = pick_text(row, stream)
        if text is not None:
            yield text


# ---------------- shard writer ----------------

class ShardWriter:
    def __init__(self, out_dir: Path, shard_tokens: int, resume_progress=None):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_tokens = int(shard_tokens)
        self.current_idx = 0
        self.tokens_in_current = 0
        self.completed_counts = []
        self.total_tokens = 0
        self._handle = None
        if resume_progress:
            cur = int(resume_progress["current_shard"])
            tok = int(resume_progress["tokens_in_current_shard"])
            # Remove/truncate anything written past the progress checkpoint.
            for p in self.out_dir.glob("shard-*.bin"):
                try:
                    idx = int(p.stem.split("-")[-1])
                except Exception:
                    continue
                if idx > cur:
                    p.unlink()
                elif idx == cur:
                    if tok == 0:
                        p.write_bytes(b"")
                    else:
                        if not p.exists() or p.stat().st_size < tok * 2:
                            raise RuntimeError(f"resume: {p} missing/shorter than progress ({tok} tokens)")
                        with open(p, "r+b") as fh:
                            fh.truncate(tok * 2)
            for idx in range(cur):
                p = self._path(idx)
                if not p.exists():
                    raise RuntimeError(f"resume: missing completed shard {p}")
                n = p.stat().st_size // 2
                self.completed_counts.append(n)
                self.total_tokens += n
            self.current_idx = cur
            self.tokens_in_current = tok
            self.total_tokens += tok
        else:
            existing = sorted(self.out_dir.glob("shard-*.bin"))
            if existing:
                raise FileExistsError(
                    f"{self.out_dir} already contains {len(existing)} shard(s) and no resumable "
                    f"progress.json was used; pass a new --out-dir or --resume-progress")

    def _path(self, idx):
        return self.out_dir / f"shard-{idx:05d}.bin"

    def _open_current(self):
        if self._handle is None:
            p = self._path(self.current_idx)
            if self.tokens_in_current > 0:
                self._handle = open(p, "r+b")
                self._handle.seek(0, os.SEEK_END)
            else:
                self._handle = open(p, "wb")

    def write_tokens(self, ids):
        pos = 0
        n = len(ids)
        while pos < n:
            if self.tokens_in_current >= self.shard_tokens:
                # Resumed with a smaller --shard-tokens than the previous leg:
                # rotate the (already over-full) current shard before writing.
                if self._handle is not None:
                    self._handle.close()
                    self._handle = None
                self.completed_counts.append(self.tokens_in_current)
                self.current_idx += 1
                self.tokens_in_current = 0
            if self.tokens_in_current == 0 and self._handle is None:
                self._open_current()
            elif self._handle is None:
                self._open_current()
            space = self.shard_tokens - self.tokens_in_current
            take = min(space, n - pos)
            chunk = array.array("H", ids[pos:pos + take])
            if sys.byteorder == "big":
                chunk.byteswap()
            self._handle.write(chunk.tobytes())
            pos += take
            self.tokens_in_current += take
            self.total_tokens += take
            if self.tokens_in_current == self.shard_tokens:
                self._handle.close()
                self._handle = None
                self.completed_counts.append(self.shard_tokens)
                self.current_idx += 1
                self.tokens_in_current = 0

    def flush_handle(self):
        if self._handle is not None:
            self._handle.flush()

    def finish(self):
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def all_counts(self):
        counts = list(self.completed_counts)
        if self.tokens_in_current > 0:
            counts.append(self.tokens_in_current)
        return counts


# ---------------- main ----------------

def build_parser():
    p = argparse.ArgumentParser(description="Tokenize one corpus source into uint16 shards")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--stream", choices=["zh", "en", "code"], required=True)
    p.add_argument("--source-type", choices=["local", "hf"], required=True)
    p.add_argument("--source-path", default="", help="local file/dir (for --source-type local)")
    p.add_argument("--source-repo", default="", help="HF dataset id (for --source-type hf)")
    p.add_argument("--source-config", default="", help="HF config/subset name (e.g. stack-edu language)")
    p.add_argument("--source-split", default="train")
    p.add_argument("--max-tokens", type=int, required=True, help="tokens to write in THIS invocation/segment")
    p.add_argument("--shard-tokens", type=int, default=25_000_000)
    p.add_argument("--tokenizer", default="gpt2", help="tokenizer.json path or HF name (default: gpt2)")
    p.add_argument("--skip-docs", type=int, default=0, help="records to skip in the source before writing (chunking)")
    p.add_argument("--min-chars", type=int, default=None, help="drop docs shorter than this (default: zh/en=100, code=20)")
    p.add_argument("--max-chars", type=int, default=200_000, help="truncate docs to this many chars before encoding")
    p.add_argument("--batch-docs", type=int, default=200)
    p.add_argument("--batch-chars", type=int, default=4_000_000)
    p.add_argument("--progress-every-docs", type=int, default=2000)
    p.add_argument("--log-every-seconds", type=float, default=60.0,
                   help="minimum seconds between progress log lines (0=print at every progress checkpoint)")
    p.add_argument("--progress-every-seconds", type=float, default=60.0,
                   help="minimum seconds between progress.json writes at checkpoints (0=write at every checkpoint); "
                        "interrupt/final writes are always forced")
    p.add_argument("--block-chars", type=int, default=0,
                   help="accumulate records (e.g. code lines from a concatenated .txt) into blocks of ~this many chars before encoding; 0=one doc per record")
    p.add_argument("--resume-progress", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--init-from-dir", default="",
                   help="previous chunk output dir: copy its shards+progress.json here, then resume")
    return p


def main():
    args = build_parser().parse_args()
    if args.max_tokens <= 0 or args.shard_tokens <= 0:
        raise SystemExit("--max-tokens and --shard-tokens must be positive")
    min_chars = args.min_chars if args.min_chars is not None else (20 if args.stream == "code" else 100)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.init_from_dir:
        src = Path(args.init_from_dir)
        if any(out_dir.glob("shard-*.bin")):
            raise SystemExit("--init-from-dir requires an empty --out-dir (or omit --init-from-dir to resume in place)")
        copied = 0
        copied_bytes = 0
        for f in sorted(src.glob("shard-*.bin")) + ([src / "progress.json"] if (src / "progress.json").exists() else []):
            shutil.copy2(f, out_dir / f.name)
            copied += 1
            copied_bytes += f.stat().st_size
        print(f"[prepare] init-from-dir: copied {copied} files ({copied_bytes / 1e9:.2f} GB) from {src}", flush=True)

    progress_path = out_dir / "progress.json"
    resume_progress = None
    if args.resume_progress and progress_path.exists():
        resume_progress = json.loads(progress_path.read_text(encoding="utf-8"))
        print(f"[prepare] resuming from progress.json: docs_seen={resume_progress.get('docs_seen_total')} "
              f"tokens_in_dir={resume_progress.get('tokens_written_total')}", flush=True)

    tok, eos_id = load_tokenizer(args.tokenizer)
    print(f"[prepare] tokenizer={args.tokenizer} vocab={tok.get_vocab_size()} eos_id={eos_id} "
          f"stream={args.stream} source={args.source_type}", flush=True)

    writer = ShardWriter(out_dir, args.shard_tokens, resume_progress=resume_progress)
    initial_tokens = writer.total_tokens
    skip_docs = int(resume_progress["docs_seen_total"]) if resume_progress else args.skip_docs
    if resume_progress and args.skip_docs and args.skip_docs != skip_docs:
        print(f"[prepare] WARNING: --skip-docs {args.skip_docs} ignored; progress.json says {skip_docs}", flush=True)
    print(f"[prepare] out={out_dir} existing_tokens={initial_tokens:,} skip_docs={skip_docs:,} "
          f"this_run_max_tokens={args.max_tokens:,} shard_tokens={args.shard_tokens:,}", flush=True)

    if args.source_type == "local":
        if not args.source_path:
            raise SystemExit("--source-path is required for --source-type local")
        files = discover_local_files(args.source_path)
        total_bytes = sum(f.stat().st_size for f in files)
        print(f"[prepare] local source: {len(files)} files, {total_bytes / 1e9:.2f} GB compressed/raw", flush=True)
        records = iter_local_records(args.source_path, args.stream)
    else:
        if not args.source_repo:
            raise SystemExit("--source-repo is required for --source-type hf")
        print(f"[prepare] hf source: repo={args.source_repo} config={args.source_config or '-'} "
              f"split={args.source_split} (streaming)", flush=True)
        records = iter_hf_records(args.source_repo, args.source_config or None,
                                  args.source_split, args.stream)

    docs_seen_total = 0
    docs_iterated = 0
    docs_accepted = 0
    tokens_this_run = 0
    texts = []
    texts_chars = 0
    block_parts = []
    block_len = 0
    start_wall = time.time()
    last_log_monotonic = time.monotonic()
    last_progress_monotonic = None
    stop_reason = "source_exhausted"

    def flush_texts():
        nonlocal tokens_this_run, texts, texts_chars, docs_accepted, block_len
        if block_parts:
            # Incorporate any partial block so progress.json never claims
            # docs whose tokens were not written yet.
            texts.append("\n".join(block_parts)[:args.max_chars])
            docs_accepted += 1
            block_parts.clear()
            block_len = 0
        if not texts:
            return
        encoded = tok.encode_batch(texts, add_special_tokens=False)
        for enc in encoded:
            ids = enc.ids
            if ids:
                writer.write_tokens(ids)
                writer.write_tokens([eos_id])
                tokens_this_run += len(ids) + 1
        texts = []
        texts_chars = 0

    def write_progress(completed=False):
        writer.flush_handle()
        _atomic_write_json(progress_path, {
            "stream": args.stream,
            "source_type": args.source_type,
            "docs_seen_total": docs_seen_total,
            "docs_iterated_this_run": docs_iterated,
            "docs_accepted_this_run": docs_accepted,
            "tokens_written_total": writer.total_tokens,
            "tokens_written_this_run": tokens_this_run,
            "initial_tokens_in_dir": initial_tokens,
            "run_max_tokens": args.max_tokens,
            "shard_tokens": args.shard_tokens,
            "current_shard": writer.current_idx,
            "tokens_in_current_shard": writer.tokens_in_current,
            "completed": completed,
            "updated_at": _now_iso(),
        })

    def print_progress(tag):
        elapsed = max(1e-9, time.time() - start_wall)
        print(f"[prepare] {tag} docs_seen={docs_seen_total:,} iterated={docs_iterated:,} "
              f"accepted={docs_accepted:,} tokens_this_run={tokens_this_run:,} "
              f"tokens_total_dir={writer.total_tokens:,} "
              f"rate={tokens_this_run / elapsed:,.0f} tok/s elapsed={elapsed / 60:.1f}min", flush=True)

    def should_print_progress(force=False):
        # Progress checkpoints (progress.json writes) stay frequent for safe
        # resume, but terminal log lines are throttled: at Kaggle rates the
        # old per-checkpoint prints (every 2000 docs/lines) flooded the UI.
        nonlocal last_log_monotonic
        if force or args.log_every_seconds <= 0:
            last_log_monotonic = time.monotonic()
            return True
        now = time.monotonic()
        if now - last_log_monotonic >= args.log_every_seconds:
            last_log_monotonic = now
            return True
        return False

    def should_write_progress(force=False):
        # progress.json (atomic + fsync) is the resume checkpoint.  Writing
        # it at every 2000-doc checkpoint means ~250k fsyncs just to skip
        # 500M lines.  Throttle writes to at most once per interval; the
        # shard handle is still flushed to the OS at every checkpoint and
        # interrupt/final paths force a write, so a kill loses at most one
        # interval of work and resume truncates shards back to the last
        # written progress (safe: docs are reprocessed, never duplicated).
        nonlocal last_progress_monotonic
        if force or args.progress_every_seconds <= 0 or last_progress_monotonic is None:
            last_progress_monotonic = time.monotonic()
            return True
        now = time.monotonic()
        if now - last_progress_monotonic >= args.progress_every_seconds:
            last_progress_monotonic = now
            return True
        return False

    try:
        for raw in records:
            docs_seen_total += 1
            if docs_seen_total <= skip_docs:
                if docs_seen_total % max(1, args.progress_every_docs) == 0:
                    if should_write_progress():
                        write_progress(completed=False)
                    if should_print_progress():
                        print(f"[prepare] skipping already-consumed docs {docs_seen_total:,}/{skip_docs:,}", flush=True)
                continue
            docs_iterated += 1
            text = raw if isinstance(raw, str) else pick_text(raw, args.stream)
            if args.block_chars and args.block_chars > 0:
                if text is None:
                    pass
                else:
                    block_parts.append(text)
                    block_len += len(text) + 1
                    if block_len >= args.block_chars:
                        text = "\n".join(block_parts)
                        block_parts = []
                        block_len = 0
                    else:
                        text = None  # still accumulating this block
            if text is not None and len(text.strip()) >= min_chars:
                if len(text) > args.max_chars:
                    text = text[:args.max_chars]
                texts.append(text)
                texts_chars += len(text)
                docs_accepted += 1
            if len(texts) >= args.batch_docs or texts_chars >= args.batch_chars:
                flush_texts()
            if docs_iterated % max(1, args.progress_every_docs) == 0:
                flush_texts()
                writer.flush_handle()
                if should_write_progress():
                    write_progress(completed=False)
                if should_print_progress():
                    print_progress("progress")
            if tokens_this_run >= args.max_tokens:
                stop_reason = "max_tokens"
                break
    except KeyboardInterrupt:
        flush_texts()
        write_progress(completed=False)
        print_progress("interrupted; progress saved, rerun same command to resume")
        raise SystemExit(130)

    flush_texts()
    writer.finish()
    write_progress(completed=True)

    manifest = {
        "kind": "l_series_corpus_chunk",
        "stream": args.stream,
        "source": {
            "type": args.source_type,
            "path": args.source_path or None,
            "repo": args.source_repo or None,
            "config": args.source_config or None,
            "split": args.source_split,
        },
        "tokenizer": {"arg": args.tokenizer, "vocab_size": tok.get_vocab_size(), "eos_token": EOS_TOKEN, "eos_id": eos_id},
        "token_dtype": "uint16",
        "shard_tokens_config": args.shard_tokens,
        "docs_seen_total": docs_seen_total,
        "docs_iterated_this_run": docs_iterated,
        "docs_accepted_this_run": docs_accepted,
        "skip_docs_at_start": skip_docs,
        "tokens_written_this_run": tokens_this_run,
        "tokens_written_total_in_dir": writer.total_tokens,
        "stop_reason": stop_reason,
        "shards": [{"file": f"shard-{i:05d}.bin", "tokens": n}
                   for i, n in enumerate(writer.all_counts())],
        "finished_at": _now_iso(),
    }
    _atomic_write_json(out_dir / "manifest.json", manifest)
    print(f"[prepare] DONE stream={args.stream} stop={stop_reason} docs_seen_total={docs_seen_total:,} "
          f"tokens_this_run={tokens_this_run:,} tokens_total_dir={writer.total_tokens:,} "
          f"shards={len(manifest['shards'])} -> {out_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
