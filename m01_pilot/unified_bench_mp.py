"""Multiprocess wrapper around m01_pilot.unified_bench (same frozen protocol & output schema).

Speeds up the int8 ONNX benchmark by running prompt shards in parallel worker processes.
"""
import argparse
import json
import multiprocessing as mp
import os
import re
import time
from collections import OrderedDict
from fractions import Fraction

import numpy as np

from .common import extract_python_block
from .unified_bench import (
    M01Runner, user_text, valid_numeric_answer, extract_answer, grade,
    keyword_label, kw_hit, expr_ops_from_code, balanced_pick, load_jsonl,
)

ERR_FB = "运行错误: ValueError: 结果与题意不符"
_G = {}


def _init(onnx_path, tokenizer_path):
    _G["runner"] = M01Runner(onnx_path, tokenizer_path, threads=1)


def _task(task):
    subset, idx, item = task
    r = _G["runner"]
    q = item["question"]
    if subset == "keyword":
        ctx = r.enc("<|user|>" + user_text(q) + "<|end|><|assistant|>")
        g, txt = r.generate(ctx, 192)
        code = extract_python_block(txt)
        ops = expr_ops_from_code(code) if code else None
        pred = keyword_label(q, ops)
        exp = str(item.get("expected_keyword", "none")).strip().lower()
        hit = True if exp in ("", "none") else kw_hit(item.get("expected_keyword", "none"), pred)
        return {"subset": subset, "idx": idx, "cat": "keyword", "good": bool(hit),
                "gold": item.get("expected_keyword", "none")}
    repair = subset in ("retry", "confirm")
    res = r.pipeline(q, forced_feedback=(ERR_FB if repair else None))
    good = grade(res["answer"], item["gold"])
    return {"subset": subset, "idx": idx, "cat": item.get("category", subset), "good": bool(good),
            "answer": res["answer"], "gold": item["gold"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--bench_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    bd = args.bench_dir
    formula = load_jsonl(os.path.join(bd, "formula_dev.jsonl"))[:80]
    dev_all = load_jsonl(os.path.join(bd, "dev.jsonl"))
    dev60 = balanced_pick([r for r in dev_all if r.get("kind") == "one_round"], 60)
    r2 = balanced_pick([r for r in dev_all if r.get("kind") == "round2"], 24)
    confirm = load_jsonl(os.path.join(bd, "confirm_check.jsonl"))[:24]
    kw = load_jsonl(os.path.join(bd, "keyword_dev.jsonl"))[:165]
    c_items = []
    for it in confirm:
        m = re.search(r"Answer:\s*([^\n]+)", it.get("prompt", ""))
        c_items.append({"question": it["question"], "answer": m.group(1).strip() if m else "", "category": "confirm"})

    tasks = []
    for name, items in (("formula", formula), ("dev", dev60), ("retry", r2), ("confirm", c_items), ("keyword", kw)):
        for i, it in enumerate(items):
            it2 = dict(it)
            it2["gold"] = it.get("answer", "")
            tasks.append((name, i, it2))

    t0 = time.time()
    ctx = mp.get_context("spawn")
    results = []
    with ctx.Pool(args.workers, initializer=_init, initargs=(args.onnx, args.tokenizer)) as pool:
        for k, res in enumerate(pool.imap_unordered(_task, tasks, chunksize=1), 1):
            results.append(res)
            if k % 25 == 0 or k == len(tasks):
                print(f"[unified-mp] {k}/{len(tasks)} ({time.time()-t0:.0f}s)", flush=True)

    def agg(sub):
        rs = [r for r in results if r["subset"] == sub]
        ok = sum(r["good"] for r in rs)
        by_cat = {}
        for r in rs:
            d = by_cat.setdefault(r["cat"], [0, 0])
            d[0] += 1
            d[1] += int(r["good"])
        return rs, ok, len(rs), {c: {"n": v[0], "acc": round(v[1] / max(1, v[0]), 4)} for c, v in by_cat.items()}

    f_rs, f_ok, f_n, f_by = agg("formula")
    d_rs, d_ok, d_n, d_by = agg("dev")
    r2_rs, r2_ok, r2_n, r2_by = agg("retry")
    c_rs, c_ok, c_n, c_by = agg("confirm")
    kw_rs, kw_ok, kw_n, _ = agg("keyword")
    kw_expected = [r for r in kw_rs if str(r.get("gold", "")).strip().lower() not in ("", "none")]
    # expected keyword count: rows whose expected_keyword is not none
    kw_exp_n = sum(1 for it in kw if str(it.get("expected_keyword", "")).strip().lower() not in ("", "none"))
    kw_hits = sum(r["good"] for r in kw_rs if str(r.get("gold", "")).strip().lower() not in ("", "none"))

    f_acc, d_acc, r2_acc, c_acc, kw_acc = f_ok / max(1, f_n), d_ok / max(1, d_n), r2_ok / max(1, r2_n), c_ok / max(1, c_n), kw_hits / max(1, kw_exp_n)
    total = (f_acc + d_acc + r2_acc + c_acc + kw_acc) / 5
    result = {
        "model": "NLA-M0.1-flash-preview (20M)",
        "weights": os.path.basename(args.onnx),
        "overall_score": f"{total*100:.2f}%",
        "metrics_display": {
            "公式测试": round(f_acc * 100, 2),
            "原 dev": round(d_acc * 100, 2),
            "纠错标签": round(r2_acc * 100, 2),
            "Confirm": round(c_acc * 100, 2),
            "Keyword 召回": round(kw_acc * 100, 2),
            "总分": round(total * 100, 2),
        },
        "details": {
            "formula_by_cat": f_by, "dev_by_cat": d_by, "retry_by_cat": r2_by, "confirm_by_cat": c_by,
            "keyword_full": {"n": kw_n, "expected_kw_n": kw_exp_n, "expected_kw_hit": kw_hits,
                             "expected_kw_recall": round(kw_acc, 4)},
        },
        "protocol": {
            "formula_dev": "formula_dev.jsonl[:80], production M0.1 Python/SymPy pipeline, abs(val-gold)<1e-4",
            "dev_60": "balanced_pick(kind=='one_round', 60) from dev.jsonl, production pipeline",
            "retry_24": "balanced_pick(kind=='round2', 24); native code repair wrapper (tool feedback '运行错误: ValueError: 结果与题意不符'), graded by final answer abs(val-gold)<1e-4",
            "confirm_24": "confirm_check.jsonl 24 false-FAIL items; same native repair feedback, gold parsed from attempt Answer line",
            "keyword_165": "keyword_dev.jsonl[:165], deterministic det_expr on Expression ops synthesized from model code (fallback to question keywords when no code produced)",
            "total": "unweighted arithmetic mean of the 5 percentages",
        },
        "eval_wall_sec": round(time.time() - t0, 1),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result["metrics_display"], ensure_ascii=False), flush=True)
    print("saved ->", args.out, f"({result['eval_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
