"""Smoke tests for L-series step-1 code. Run: ``python l_series/test_smoke.py``.

- Data loader tests use only the standard library and always run.
- Model tests require torch and are skipped (with a loud notice) if torch is
  not installed, so this file stays runnable on a bare CPU box; on Kaggle
  (torch preinstalled) everything executes.
"""

import array
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import MixtureLoader, TokenStream, build_pattern  # noqa: E402


def _write_shards(root: Path, name: str, total_tokens: int, shard_tokens: int, base=0):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    written = 0
    idx = 0
    while written < total_tokens:
        n = min(shard_tokens, total_tokens - written)
        arr = array.array("H", [(base + written + i) % 60000 for i in range(n)])
        with open(d / f"shard-{idx:05d}.bin", "wb") as f:
            f.write(arr.tobytes())
        written += n
        idx += 1
    return d


def test_data_loader(tmp: Path):
    seq_len = 16
    dirs = {
        "zh": [_write_shards(tmp, "zh", 5000, 1000, base=1000)],
        "en": [_write_shards(tmp, "en", 3000, 700, base=20000)],
        "code": [_write_shards(tmp, "code", 900, 300, base=40000)],
    }
    streams = {k: TokenStream(v, name=k) for k, v in dirs.items()}
    weights = {"zh": 0.55, "en": 0.35, "code": 0.10}

    pattern = build_pattern(weights, period=20)
    from collections import Counter
    assert Counter(pattern) == {"zh": 11, "en": 7, "code": 2}, Counter(pattern)

    loader = MixtureLoader(streams, weights, seq_len=seq_len, pattern_period=20)

    # Ratio over a full period and over several steps.
    seen = Counter()
    for gid in range(200):
        src, arr = loader.get_sequence(gid)
        seen[src] += 1
        assert len(arr) == seq_len + 1
    assert seen == {"zh": 110, "en": 70, "code": 20}, seen

    # Read spanning a shard boundary returns contiguous tokens.
    joined = streams["zh"].read(999, 5)
    assert list(joined) == [1999, 2000, 2001, 2002, 2003], list(joined)

    # DDP geometry: ranks/micro-batches are disjoint and together cover
    # exactly the global ids of the step.
    world, micro, accum, step = 2, 3, 2, 7
    seqs_per_step = world * micro * accum
    all_rows = {}
    for rank in range(world):
        for mi in range(accum):
            sources, rows = loader.get_batch(step, mi, rank, world, micro, accum)
            start = step * seqs_per_step + mi * (world * micro) + rank * micro
            for j, row in enumerate(rows):
                gid = start + j
                assert gid not in all_rows, f"duplicate global id {gid}"
                all_rows[gid] = (sources[j], list(row))
    assert sorted(all_rows) == list(range(step * seqs_per_step, (step + 1) * seqs_per_step))
    for gid, (src, row) in list(all_rows.items())[:50]:
        src2, arr2 = loader.get_sequence(gid)
        assert src == src2 and row == list(arr2)

    # Directory order is preserved (not global path sort): appending a new
    # chunk dir at the end must not reorder already-seen tokens.
    za = _write_shards(tmp, "z-src", 200, 200, base=1111)
    aa = _write_shards(tmp, "a-src", 200, 200, base=2222)
    assert list(TokenStream([za, aa]).read(0, 1)) == [1111]
    assert list(TokenStream([aa, za]).read(0, 1)) == [2222]
    # Appending at the end keeps the original stream as a prefix.
    base_stream = TokenStream([za])
    ext_stream = TokenStream([za, aa])
    assert list(ext_stream.read(0, 200)) == list(base_stream.read(0, 200))
    assert list(ext_stream.read(200, 1)) == [2222]

    # Resume determinism: a fresh loader at the same step reproduces the batch.
    _, rows_again = loader.get_batch(step, 0, 1, world, micro, accum)
    assert [list(r) for r in rows_again] == [all_rows[step * seqs_per_step + 0 * (world * micro) + 1 * micro + j][1]
                                             for j in range(micro)]
    print("[smoke] data loader OK")


def test_model():
    try:
        import torch
    except Exception as e:  # pragma: no cover
        print(f"[smoke] WARNING: torch not available ({e}); skipping model tests")
        return

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from model import LConfig, LSeriesLM, parameter_breakdown

    # Default preset is ~0.2B and matches the analytic count exactly.
    bd = parameter_breakdown()
    assert bd["total"] == 202_215_936, bd
    assert bd["n_global_layers"] == 6 and bd["n_sliding_layers"] == 20, bd

    tiny = LConfig(vocab_size=257, d_model=64, n_layers=5, n_heads=4, n_kv_heads=2,
                   ff_dim=128, max_seq_len=64, sliding_window=4, global_every=4)
    assert [tiny.layer_window(i) for i in range(5)] == [4, 4, 4, None, 4]
    model = LSeriesLM(tiny)
    assert sum(p.numel() for p in model.parameters()) == parameter_breakdown(tiny)["total"]

    x = torch.randint(0, 257, (2, 32))
    y = torch.randint(0, 257, (2, 32))
    out = model(x)
    assert out["logits"].shape == (2, 32, 257)
    loss = model(x, targets=y)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)

    # Gradient checkpointing path.
    model.zero_grad(set_to_none=True)
    model.set_gradient_checkpointing(True)
    model.train()
    loss2 = model(x, targets=y)["loss"]
    loss2.backward()
    assert model.emb.weight.grad is not None

    # Sliding-window locality: with all layers sliding (window=4, seq=16),
    # changing token 0 must not affect logits at position 15, but must affect
    # nearby positions.
    local = LSeriesLM(LConfig(vocab_size=257, d_model=64, n_layers=3, n_heads=4,
                              n_kv_heads=2, ff_dim=128, max_seq_len=64,
                              sliding_window=4, global_every=0))
    local.eval()
    base = torch.randint(10, 250, (1, 16))
    changed = base.clone()
    changed[0, 0] = (int(changed[0, 0]) + 37) % 250 + 1
    with torch.no_grad():
        lb = local(base)["logits"][0]
        lc = local(changed)["logits"][0]
    assert torch.allclose(lb[15], lc[15], atol=1e-5), "token0 leaked beyond sliding window"
    assert not torch.allclose(lb[2], lc[2], atol=1e-5), "token0 should affect nearby positions"

    # Greedy generate smoke.
    gen = LSeriesLM(tiny)
    ids = gen.generate(torch.randint(0, 257, (1, 5)), max_new_tokens=4)
    assert ids.shape == (1, 9)
    print("[smoke] model OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        test_data_loader(Path(td))
    test_model()
    print("[smoke] ALL DONE")
