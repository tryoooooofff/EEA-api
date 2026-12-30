"""Mixed CoT + anti-hallucination SFT dataset for NLA-M0.1-flash-preview.

32% of samples come from gen_antihalluc (insufficient / contradictory / distractor /
transcription), the rest are original gen_cot samples (replay so single-step CoT skill
is not forgotten). Same TOOL_PROMPT and tokenizer as m01-cot-v1.

Data version: m01-cot-ah-v1
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import shutil
import signal

import numpy as np
from tokenizers import Tokenizer

from . import gen_antihalluc as ah
from . import gen_cot as gc
from .common import encode_conversation

DATA_VERSION_COT_AH = "m01-cot-ah-v1"
DEFAULT_AH_RATIO = 0.32


def build_sample(seed: int, ah_ratio: float = DEFAULT_AH_RATIO):
    rng = random.Random(seed ^ 0x5A17)
    if rng.random() < ah_ratio:
        return ah.build_ah_conversation(seed)
    return gc.build_cot_conversation(seed)


WORKER_TOK = None
WORKER_AH_RATIO = DEFAULT_AH_RATIO


def _worker_init(tok_path: str, ah_ratio: float):
    global WORKER_TOK, WORKER_AH_RATIO
    WORKER_TOK = Tokenizer.from_file(tok_path)
    WORKER_AH_RATIO = ah_ratio
    signal.signal(signal.SIGALRM, signal.SIG_DFL)


def _worker_pack(task):
    start_idx, n_tasks, base_seed, max_len, seq_len = task
    ids_blocks, mask_blocks = [], []
    buf_ids, buf_mask = [], []
    stats = {"n_samples": 0, "skipped_long": 0, "tool": 0, "repair": 0, "direct": 0,
             "refuse": 0, "ah_tool": 0, "loss_tokens": 0,
             "by_category": {}, "by_lang": {}}
    for i in range(start_idx, start_idx + n_tasks):
        seed = (base_seed + i * 1000003) & 0x7FFFFFFF
        segs, meta = build_sample(seed, WORKER_AH_RATIO)
        enc = encode_conversation(WORKER_TOK, segs, max_len=max_len)
        stats["n_samples"] += 1
        stats[meta["mode"]] = stats.get(meta["mode"], 0) + 1
        cat = meta.get("category") or meta.get("domain", "")
        stats["by_category"][cat] = stats["by_category"].get(cat, 0) + 1
        lang = meta.get("lang", "zh")
        stats["by_lang"][lang] = stats["by_lang"].get(lang, 0) + 1
        if enc is None:
            stats["skipped_long"] += 1
            continue
        ids, mask = enc
        stats["loss_tokens"] += sum(mask)
        buf_ids.extend(ids)
        buf_mask.extend(mask)
        while len(buf_ids) >= seq_len:
            ids_blocks.append(np.asarray(buf_ids[:seq_len], dtype=np.uint16))
            mask_blocks.append(np.asarray(buf_mask[:seq_len], dtype=np.uint8))
            buf_ids = buf_ids[seq_len:]
            buf_mask = buf_mask[seq_len:]
    return ids_blocks, mask_blocks, stats


def _merge_stats(agg, st):
    for k, v in st.items():
        if isinstance(v, dict):
            d = agg.setdefault(k, {})
            for kk, vv in v.items():
                d[kk] = d.get(kk, 0) + vv
        else:
            agg[k] = agg.get(k, 0) + v


def generate_mixed_dataset(out_dir: str, tokenizer_path: str, target_tokens: int = 40_000_000,
                           seq_len: int = 512, seed: int = 202631,
                           ah_ratio: float = DEFAULT_AH_RATIO, num_workers: int = 4):
    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer.from_file(tokenizer_path)
    actual_vocab = tok.get_vocab_size()
    assert actual_vocab == 16384, f"expected v2 tokenizer vocab 16384, got {actual_vocab}"
    tok_dst = os.path.join(out_dir, "tokenizer.json")
    if os.path.abspath(tokenizer_path) != os.path.abspath(tok_dst):
        shutil.copyfile(tokenizer_path, tok_dst)

    ids_path = os.path.join(out_dir, "train_ids.bin")
    mask_path = os.path.join(out_dir, "train_mask.bin")
    total_written = 0
    agg = {"n_samples": 0, "skipped_long": 0, "tool": 0, "repair": 0, "direct": 0,
           "refuse": 0, "ah_tool": 0, "loss_tokens": 0, "by_category": {}, "by_lang": {}}
    batch_tasks = 100
    next_start = 0
    next_log_tokens = 10_000_000
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")

    with open(ids_path, "wb") as f_ids, open(mask_path, "wb") as f_mask:
        with ctx.Pool(processes=num_workers, initializer=_worker_init,
                      initargs=(tok_dst, ah_ratio)) as pool:
            try:
                while total_written < target_tokens:
                    tasks = [(next_start + k * batch_tasks, batch_tasks, seed, 512, seq_len)
                             for k in range(num_workers)]
                    for ids_blocks, mask_blocks, st in pool.imap_unordered(_worker_pack, tasks):
                        next_start += num_workers * batch_tasks
                        for arr_i, arr_m in zip(ids_blocks, mask_blocks):
                            arr_i.tofile(f_ids)
                            arr_m.tofile(f_mask)
                            total_written += int(arr_i.size)
                        _merge_stats(agg, st)
                        if total_written >= next_log_tokens:
                            print(f"[gen-cot-ah] tokens written ~{total_written/1e6:.1f}M / {target_tokens/1e6:.1f}M", flush=True)
                            next_log_tokens += 10_000_000
                        if total_written >= target_tokens:
                            break
            finally:
                pool.terminate()
                pool.join()

    f_size_check = os.path.getsize(ids_path) // 2
    num_blocks = f_size_check // seq_len
    manifest = {
        "data_version": DATA_VERSION_COT_AH,
        "vocab_size": actual_vocab,
        "seq_len": seq_len,
        "num_blocks": num_blocks,
        "total_tokens": int(f_size_check),
        "stats": agg,
        "ah_ratio": ah_ratio,
        "seed": seed,
        "format": "cot_ah_mixed",
    }
    with open(os.path.join(out_dir, "data_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    samples = []
    j = 0
    while len(samples) < 240 and j < 5000:
        segs, meta = ah.build_ah_conversation(910000 + j * 7919)
        j += 1
        samples.append({
            "id": f"ah-{len(samples)}",
            "category": meta["category"], "lang": meta["lang"], "mode": meta["mode"],
            "question": meta["question"], "thought": meta["thought"],
            "answer": meta["answer"], "gold": meta["gold"],
        })
    with open(os.path.join(out_dir, "ah_samples.json"), "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)
    print(f"[gen-cot-ah] Done. stats={json.dumps(agg, ensure_ascii=False)}", flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="/tmp/m01cotah")
    p.add_argument("--tokenizer_path", required=True)
    p.add_argument("--target_tokens", type=int, default=40_000_000)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--seed", type=int, default=202631)
    p.add_argument("--ah_ratio", type=float, default=DEFAULT_AH_RATIO)
    p.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 4)))
    args = p.parse_args()
    generate_mixed_dataset(args.out_dir, args.tokenizer_path, args.target_tokens,
                           args.seq_len, args.seed, args.ah_ratio, args.workers)


if __name__ == "__main__":
    main()
