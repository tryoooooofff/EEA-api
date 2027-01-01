"""Token-stream data loading for L-series pretraining.

Corpus format (what ``prepare_data.py`` writes, and what the Kaggle English
FineWeb-Edu shards already are): raw ``uint16`` little-endian token ids in
``.bin`` shard files, many shards per logical stream.  A logical stream is
the concatenation of its shard files in sorted order.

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
import os
import sys
from bisect import bisect_right
from collections import Counter
from pathlib import Path

TOKEN_DTYPE = "uint16"
_BYTES_PER_TOKEN = 2


def _is_val_shard(path: Path) -> bool:
    parts = path.stem.lower().replace("-", "_").split("_")
    return any(p in ("val", "valid", "validation", "test", "eval") for p in parts)


def discover_bin_files(dirs, include_val=False):
    """Collect .bin shard files under files/dirs (recursive).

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
            candidates = [p] if p.suffix == ".bin" else []
        elif p.is_dir():
            candidates = sorted(p.rglob("*.bin"))
        else:
            raise FileNotFoundError(f"token shard path not found: {p}")
        for f in candidates:
            if f in seen or (not include_val and _is_val_shard(f)):
                continue
            seen.add(f)
            files.append(f)
    if not files:
        raise FileNotFoundError(f"no .bin token shards found under: {list(dirs or [])}")
    return files


class TokenStream:
    """A logical concatenated uint16 token stream over multiple shard files."""

    def __init__(self, dirs, name="", include_val=False):
        self.name = name
        self.files = discover_bin_files(dirs, include_val=include_val)
        self._starts = []   # global token offset of each file
        self._counts = []   # tokens per file
        total = 0
        for f in self.files:
            size = os.path.getsize(f)
            if size % _BYTES_PER_TOKEN != 0:
                raise ValueError(f"{f}: file size {size} is not a multiple of 2 bytes (uint16 tokens)")
            n = size // _BYTES_PER_TOKEN
            self._starts.append(total)
            self._counts.append(n)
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
            fh.seek(file_off * _BYTES_PER_TOKEN)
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
