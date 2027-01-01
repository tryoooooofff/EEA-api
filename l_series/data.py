"""Token-stream data loading for L-series pretraining.

Corpus format (what ``prepare_data.py`` writes): raw ``uint16`` little-endian
token ids in ``.bin`` shard files, many shards per logical stream.  A logical
stream is the concatenation of its shard files in sorted order.

The Kaggle English FineWeb-Edu upload (``namanchanana/fineweb``) instead
stores each shard as a ``.npy`` file holding a 1-D ``uint16`` array.  The
loader understands those too: it parses the small .npy header, counts tokens
from the declared shape, and reads payloads at the header offset -- so the
mounted dataset can be trained from directly, without a 20 GB conversion.

Sampling is *stateless and deterministic*: a global sequence id (derived from
the optimizer step, micro-batch index, rank, and batch geometry) maps to
(source, per-source ordinal) through a fixed interleaving pattern that
realises the target mixture by sequence count (zh 55% / en 35% / code 10%
with the default period of 20 sequences).  Because each sequence consumes
exactly ``seq_len + 1`` tokens (input + shifted target) from its source
stream, the training step number alone is a complete resume cursor -- no
separate sampler state needs to be checkpointed, and DDP ranks never see
each other's sequences as long as the batch geometry is unchanged.

This module deliberately uses only the standard library (``array``) so the
loader logic can be unit-tested without torch/numpy installed.
"""

import array
import ast
import os
import struct
import sys
from bisect import bisect_right
from collections import Counter
from pathlib import Path

TOKEN_DTYPE = "uint16"
_BYTES_PER_TOKEN = 2


def _npy_data_layout(path: Path):
    """Return (payload byte offset, token count) for a 1-D uint16 .npy file."""
    with open(path, "rb") as fh:
        prefix = fh.read(8)
        if len(prefix) < 8 or prefix[:6] != b"\x93NUMPY":
            raise ValueError(f"{path}: not a .npy file (bad magic)")
        major = prefix[6]
        if major == 1:
            raw = fh.read(2)
            if len(raw) < 2:
                raise ValueError(f"{path}: truncated .npy header")
            (hlen,) = struct.unpack("<H", raw)
            offset = 10
        elif major in (2, 3):
            raw = fh.read(4)
            if len(raw) < 4:
                raise ValueError(f"{path}: truncated .npy header")
            (hlen,) = struct.unpack("<I", raw)
            offset = 12
        else:
            raise ValueError(f"{path}: unsupported .npy format version {major}.{prefix[7]}")
        header = fh.read(hlen).decode("latin1")
    try:
        info = ast.literal_eval(header.strip())
    except Exception as e:
        raise ValueError(f"{path}: cannot parse .npy header {header!r}") from e
    descr = info.get("descr")
    if descr not in ("<u2", "|u2"):
        raise ValueError(f"{path}: .npy dtype {descr!r} is not uint16 ('<u2')")
    if info.get("fortran_order"):
        raise ValueError(f"{path}: Fortran-order .npy arrays are not supported")
    shape = info.get("shape")
    if not isinstance(shape, tuple) or len(shape) != 1:
        raise ValueError(f"{path}: expected a 1-D .npy array, got shape {shape!r}")
    count = int(shape[0])
    payload_off = offset + hlen
    size = os.path.getsize(path)
    if size != payload_off + count * _BYTES_PER_TOKEN:
        raise ValueError(
            f"{path}: .npy payload size mismatch (file {size} bytes, "
            f"header offset {payload_off} + {count} tokens x 2 bytes)")
    return payload_off, count


def _is_val_shard(path: Path) -> bool:
    parts = path.stem.lower().replace("-", "_").split("_")
    return any(p in ("val", "valid", "validation", "test", "eval") for p in parts)


def discover_bin_files(dirs, include_val=False):
    """Collect .bin/.npy shard files under files/dirs (recursive).

    Ordering contract (important for resume-by-step): directories/files are
    taken in the order given on the command line, and only *within* each
    directory are shards sorted by name.  Appending a new chunk directory at
    the end of the argument list therefore appends its tokens at the end of
    the stream and cannot shift existing offsets, whereas a global path sort
    could reorder previously-seen tokens when a new mount appears.
    """
    files = []
    seen = set()
    for d in dirs or []:
        p = Path(d)
        if p.is_file():
            candidates = [p] if p.suffix.lower() in (".bin", ".npy") else []
        elif p.is_dir():
            candidates = sorted([*p.rglob("*.bin"), *p.rglob("*.npy")])
        else:
            raise FileNotFoundError(f"token shard path not found: {p}")
        for f in candidates:
            if f in seen or (not include_val and _is_val_shard(f)):
                continue
            seen.add(f)
            files.append(f)
    if not files:
        raise FileNotFoundError(f"no .bin/.npy token shards found under: {list(dirs or [])}")
    return files


class TokenStream:
    """A logical concatenated uint16 token stream over multiple shard files."""

    def __init__(self, dirs, name="", include_val=False):
        self.name = name
        self.files = discover_bin_files(dirs, include_val=include_val)
        self._starts = []        # global token offset of each file
        self._counts = []        # tokens per file
        self._byte_offsets = []  # payload start within each file (0 for .bin, header size for .npy)
        total = 0
        for f in self.files:
            if f.suffix.lower() == ".npy":
                byte_off, n = _npy_data_layout(f)
            else:
                byte_off = 0
                size = os.path.getsize(f)
                if size % _BYTES_PER_TOKEN != 0:
                    raise ValueError(f"{f}: file size {size} is not a multiple of 2 bytes (uint16 tokens)")
                n = size // _BYTES_PER_TOKEN
            self._starts.append(total)
            self._counts.append(n)
            self._byte_offsets.append(byte_off)
            total += n
        self.total_tokens = total
        self._last_path = None
        self._last_handle = None

    def __len__(self):
        return self.total_tokens

    def _handle_for(self, path: Path):
        if self._last_handle is not None and self._last_path == path:
            return self._last_handle
        if self._last_handle is not None:
            try:
                self._last_handle.close()
            except Exception:
                pass
        self._last_handle = open(path, "rb")
        self._last_path = path
        return self._last_handle

    def read(self, offset: int, length: int) -> array.array:
        """Read ``length`` tokens starting at global ``offset`` (may span shards)."""
        if offset < 0 or length < 0 or offset + length > self.total_tokens:
            raise IndexError(
                f"stream {self.name!r}: read [{offset}, {offset + length}) out of range "
                f"(total_tokens={self.total_tokens})")
        out = array.array("H")
        remaining = length
        pos = offset
        while remaining > 0:
            idx = bisect_right(self._starts, pos) - 1
            file_off = pos - self._starts[idx]
            take = min(remaining, self._counts[idx] - file_off)
            fh = self._handle_for(self.files[idx])
            fh.seek(self._byte_offsets[idx] + file_off * _BYTES_PER_TOKEN)
            raw = fh.read(take * _BYTES_PER_TOKEN)
            if len(raw) != take * _BYTES_PER_TOKEN:
                raise IOError(f"short read on {self.files[idx]} at token {file_off}")
            chunk = array.array("H")
            chunk.frombytes(raw)
            if sys.byteorder == "big":
                chunk.byteswap()
            out.extend(chunk)
            pos += take
            remaining -= take
        return out

    def summary(self):
        return {"name": self.name, "files": len(self.files), "total_tokens": self.total_tokens}


def build_pattern(weights, period=20):
    """Interleave sources evenly so every ``period`` sequences match the mix.

    ``weights`` maps source name -> fraction (need not sum to 1).  A greedy
    deficit algorithm spreads each source's slots through the period instead
    of clumping them (e.g. zh,en,zh,code,zh,... rather than all zh first).
    """
    if period <= 0:
        raise ValueError("pattern period must be positive")
    total_w = float(sum(weights.values()))
    if total_w <= 0:
        raise ValueError("weights must sum to a positive value")
    names = list(weights.keys())
    quota = {n: float(weights[n]) / total_w for n in names}
    assigned = {n: 0 for n in names}
    pattern = []
    for i in range(period):
        # pick the source furthest behind its ideal cumulative share
        best = max(names, key=lambda n: (quota[n] * (i + 1) - assigned[n], -names.index(n)))
        pattern.append(best)
        assigned[best] += 1
    return pattern


class MixtureLoader:
    """Deterministic mixture sampler over named TokenStreams.

    Global sequence geometry (must match across ranks and across resume):
        sequences_per_step = world_size * micro_batch * grad_accum
        global_id(step, micro_idx, rank, j)
            = step * sequences_per_step
              + micro_idx * (world_size * micro_batch)
              + rank * micro_batch + j
    """

    def __init__(self, streams, weights, seq_len=2048, pattern_period=20):
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if not streams:
            raise ValueError("at least one stream is required")
        for name, s in streams.items():
            if s.total_tokens < seq_len + 1:
                raise ValueError(f"stream {name!r} has only {s.total_tokens} tokens, need >= {seq_len + 1}")
        self.streams = dict(streams)
        self.weights = {k: float(v) for k, v in weights.items()}
        self.seq_len = int(seq_len)
        self.pattern = build_pattern(self.weights, period=pattern_period)
        self.pattern_counts = Counter(self.pattern)
        self.num_seqs = {
            name: s.total_tokens // (self.seq_len + 1) for name, s in self.streams.items()
        }

    def signature(self):
        return {
            "seq_len": self.seq_len,
            "pattern": list(self.pattern),
            "weights": dict(self.weights),
            "stream_totals": {k: v.total_tokens for k, v in self.streams.items()},
            "stream_files": {k: len(v.files) for k, v in self.streams.items()},
        }

    def locate(self, global_id: int):
        """Map a global sequence id to (source_name, token_offset)."""
        period = len(self.pattern)
        cycles, pos = divmod(int(global_id), period)
        source = self.pattern[pos]
        before_in_cycle = sum(1 for p in self.pattern[:pos] if p == source)
        ordinal = cycles * self.pattern_counts[source] + before_in_cycle
        ordinal %= self.num_seqs[source]  # wrap to next epoch over this source
        return source, ordinal * (self.seq_len + 1)

    def get_sequence(self, global_id: int):
        source, offset = self.locate(global_id)
        return source, self.streams[source].read(offset, self.seq_len + 1)

    def get_batch(self, step, micro_idx, rank, world_size, micro_batch, grad_accum):
        """Return (source_names, rows) where rows are uint16 arrays of length seq_len+1."""
        seqs_per_step = world_size * micro_batch * grad_accum
        start = step * seqs_per_step + micro_idx * (world_size * micro_batch) + rank * micro_batch
        sources, rows = [], []
        for j in range(micro_batch):
            src, arr = self.get_sequence(start + j)
            sources.append(src)
            rows.append(arr)
        return sources, rows

    def source_counts_upto(self, global_id_exclusive: int):
        """How many sequences each source contributed among ids [0, global_id)."""
        counts = {k: 0 for k in self.streams}
        cycles, pos = divmod(int(global_id_exclusive), len(self.pattern))
        for name, c in self.pattern_counts.items():
            counts[name] += cycles * c
        for p in self.pattern[:pos]:
            counts[p] += 1
        return counts


def streams_from_dirs(mapping, include_val=False):
    """mapping: source name -> list of dirs/files with .bin shards."""
    return {
        name: TokenStream(dirs, name=name, include_val=include_val)
        for name, dirs in mapping.items()
    }
