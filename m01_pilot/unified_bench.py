"""Unified benchmark for NLA-M0.1-flash-preview (same frozen protocol as NLA-v2.4-Pro).

Five equal-weight metrics (simple arithmetic mean = total):
1. formula_dev[:80]      production M0.1 Python/SymPy pipeline, abs(val-gold) < 1e-4
2. dev_60                balanced_pick(kind=='one_round', 60) from dev.jsonl, same pipeline
3. retry_24              balanced_pick(kind=='round2', 24); native repair wrapper with tool
                         feedback '运行错误: ValueError: 结果与题意不符', final answer graded
4. confirm_24            confirm_check.jsonl 24 false-FAIL items, same repair feedback, gold
                         parsed from the attempt's `Answer:` line
5. keyword_165           keyword_dev.jsonl[:165], deterministic det_expr over the expression
                         synthesized from the model's own code (fallback to question keywords)

Usage:
  python -m m01_pilot.unified_bench --onnx <model_int8.onnx> --tokenizer <tokenizer.json> \
      --bench_dir <dir with dev.jsonl formula_dev.jsonl keyword_dev.jsonl confirm_check.jsonl> \
      --out unified_bench_result_new.json [--limit N]
"""
import argparse
import json
import os
import re
import time
from collections import OrderedDict
from fractions import Fraction

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .common import END_ID, extract_python_block, run_code_sandbox


def user_text(question: str) -> str:
    return (
        f"题目: {question}\n"
        "模式: 工具。请编写 Python 代码（可用 sympy）计算，用 print 打印最终结果；"
        "收到工具返回后把结果写为“答：数值”。若代码报错则修正后重试。"
    )


_NUM_TOKEN = r"-?\d+(?:\.\d+)?(?:/-?\d+)?"
_NUM_ANS_RE = re.compile(rf"^\s*{_NUM_TOKEN}(?:\s*[,，]\s*{_NUM_TOKEN})*\s*\.?\s*$")


def valid_numeric_answer(ans) -> bool:
    if not ans or not isinstance(ans, str):
        return False
    s = ans.strip().replace("，", ",")
    if len(s) > 60 or not _NUM_ANS_RE.match(s):
        return False
    try:
        for part in s.rstrip(".").split(","):
            p = part.strip()
            if "/" in p:
                a, b = p.split("/", 1)
                float(a) / float(b)
            else:
                float(p)
        return True
    except Exception:
        return False


def extract_answer(final_text: str) -> str:
    t = (final_text or "").replace("<|end|>", " ").strip()
    for marker in ("答：", "答:"):
        idx = t.rfind(marker)
        if idx >= 0:
            rest = [ln.strip() for ln in t[idx + len(marker):].splitlines() if ln.strip()]
            if rest:
                cand = rest[0]
                if valid_numeric_answer(cand):
                    return cand
                m = re.match(rf"^({_NUM_TOKEN}(?:\s*[,，]\s*{_NUM_TOKEN})*)", cand)
                if m and valid_numeric_answer(m.group(1)):
                    return m.group(1)
                return ""
    if valid_numeric_answer(t):
        return t.strip()
    lines = [ln.strip() for ln in t.splitlines() if ln.strip() and "```" not in ln]
    if lines and valid_numeric_answer(lines[-1]):
        return lines[-1]
    return ""


def parse_val(s):
    s = str(s).strip().replace("，", ",")
    if "/" in s:
        a, b = s.split("/", 1)
        return Fraction(a.strip()) / Fraction(b.strip())
    return Fraction(s)


def grade(ans_text: str, gold) -> bool:
    if not ans_text:
        return False
    try:
        preds = [parse_val(p) for p in ans_text.rstrip(".").split(",") if p.strip()]
        golds = [parse_val(p) for p in str(gold).strip().replace("，", ",").split(",") if p.strip()]
    except Exception:
        return False
    if len(preds) != len(golds):
        return False
    for p, g in zip(preds, golds):
        if abs(float(p) - float(g)) >= 1e-4:
            return False
    return True


class M01Runner:
    def __init__(self, onnx_path: str, tokenizer_path: str, threads: int = 4):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(tokenizer_path)
        self.end_id = self.tok.token_to_id("<|end|>") or END_ID
        self.pad_id = self.tok.token_to_id("<|pad|>") or 0

    def enc(self, s: str):
        return self.tok.encode(s, add_special_tokens=False).ids

    def generate(self, ids, max_new: int):
        ids = [int(x) for x in ids][-480:]
        gen = []
        stop = {self.end_id, self.pad_id}
        limit = min(max_new, max(1, 500 - len(ids)))
        for _ in range(limit):
            arr = np.array([ids + gen], dtype=np.int64)
            logits = self.sess.run(None, {"input_ids": arr})[0]
            best = int(np.argmax(logits[0, -1, :]))
            del logits, arr
            if best in stop:
                break
            gen.append(best)
        return gen, self.tok.decode(gen)

    def pipeline(self, question: str, forced_feedback=None, max_code=192, max_ans=80):
        """Production-style M0.1 pipeline. If forced_feedback is given, the first code turn's
        tool feedback is replaced by it (unified repair wrapper)."""
        ctx = self.enc("<|user|>" + user_text(question) + "<|end|><|assistant|>")
        last_ok_out = ""
        final_text = ""
        steps = []
        for turn in range(3):
            g, txt = self.generate(ctx, max_ans if turn == 2 else max_code)
            code = extract_python_block(txt) if turn < 2 else None
            if code is None:
                final_text = txt
                steps.append({"turn": turn, "text": txt[:400]})
                break
            fb, ok, to = run_code_sandbox(code, timeout=2.5)
            if turn == 0 and forced_feedback is not None:
                fb = forced_feedback
                ok = False
            if ok:
                last_ok_out = fb[len("输出: "):].strip() if fb.startswith("输出: ") else ""
            steps.append({"turn": turn, "code": code[:800], "feedback": fb})
            ctx = ctx + g + [self.end_id] + self.enc(f"<|tool|>{fb}<|end|><|assistant|>")
            if len(ctx) > 470:
                ctx = ctx[-470:]
        ans = extract_answer(final_text)
        if (not valid_numeric_answer(ans)) and valid_numeric_answer(last_ok_out):
            ans = last_ok_out.strip()
        return {"answer": ans, "final_text": final_text, "steps": steps, "last_ok_out": last_ok_out}


# ---- deterministic keyword decoding (same lexicon as Pro det_expr) ----
STRONG_LEXICON = {
    "-": ["余下", "剩下", "还剩", "借出", "拿走", "送走", "带走", "用去", "花掉", "卖出",
          "吃掉", "喝掉", "去掉", "减少", "少了", "减去", "剩余", "损失", "消耗"],
    "+": ["又来", "带来", "送来", "收到", "加入", "放入", "增加"],
    "*": ["面积", "长方体", "正方体", "乘以"],
    "/": ["每份", "效率", "分成", "均分", "速度", "平均", "除以"],
}


def expr_ops_from_code(code: str):
    if not code:
        return None
    keep = []
    for ln in code.splitlines():
        st = ln.strip()
        if not st or st.startswith("import ") or st.startswith("from "):
            continue
        if st.startswith("_f") or st.startswith("_r"):
            continue
        keep.append(st)
    if not keep:
        return None
    return set(re.findall(r"[+\-*/]", "\n".join(keep)))


def keyword_label(question: str, ops):
    pairs = []
    for op, ws in STRONG_LEXICON.items():
        if ops is not None and op not in ops:
            continue
        for w in ws:
            if w in question:
                pairs.append((w, op))
    pairs.sort(key=lambda x: (-len(x[0]), x[0]))
    picked = []
    for w, op in pairs:
        if any(w in p[0] or p[0] in w for p in picked):
            continue
        picked.append((w, op))
        if len(picked) >= 2:
            break
    picked.sort(key=lambda x: -len(x[0]))
    return "; ".join(f"{w}→{op}" for w, op in picked) if picked else "none"


def kw_hit(expected: str, pred: str) -> bool:
    exp = [p.strip() for p in str(expected).split(";") if p.strip() and p.strip().lower() != "none"]
    if not exp:
        return True
    pp = [p.strip() for p in str(pred).split(";") if p.strip()]
    return all(p in pp for p in exp)


def balanced_pick(rows, k: int):
    groups = OrderedDict()
    for r in rows:
        groups.setdefault(r.get("category", "other"), []).append(r)
    idx = {c: 0 for c in groups}
    out = []
    while len(out) < k and groups:
        progressed = False
        for c in list(groups.keys()):
            if idx[c] < len(groups[c]) and len(out) < k:
                out.append(groups[c][idx[c]])
                idx[c] += 1
                progressed = True
        if not progressed:
            break
    return out


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--bench_dir", required=True)
    p.add_argument("--out", default="unified_bench_result_new.json")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="debug: limit each subset")
    args = p.parse_args()

    bd = args.bench_dir
    formula = load_jsonl(os.path.join(bd, "formula_dev.jsonl"))[:80]
    dev_all = load_jsonl(os.path.join(bd, "dev.jsonl"))
    dev60 = balanced_pick([r for r in dev_all if r.get("kind") == "one_round"], 60)
    r2 = balanced_pick([r for r in dev_all if r.get("kind") == "round2"], 24)
    confirm = load_jsonl(os.path.join(bd, "confirm_check.jsonl"))[:24]
    kw = load_jsonl(os.path.join(bd, "keyword_dev.jsonl"))[:165]
    if args.limit:
        formula, dev60, r2, confirm, kw = formula[:args.limit], dev60[:args.limit], r2[:args.limit], confirm[:args.limit], kw[:args.limit]

    runner = M01Runner(args.onnx, args.tokenizer, args.threads)
    t0 = time.time()

    def run_set(items, gold_fn, repair=False, name=""):
        ok = 0
        by_cat = {}
        t = time.time()
        for i, it in enumerate(items):
            q = it["question"]
            gold = gold_fn(it)
            r = runner.pipeline(q, forced_feedback=("运行错误: ValueError: 结果与题意不符" if repair else None))
            good = grade(r["answer"], gold)
            ok += int(good)
            cat = it.get("category", "formula")
            d = by_cat.setdefault(cat, {"n": 0, "ok": 0})
            d["n"] += 1
            d["ok"] += int(good)
            if (i + 1) % 10 == 0:
                print(f"[bench] {name}: {i+1}/{len(items)} acc={ok/(i+1):.3f} ({time.time()-t:.0f}s)", flush=True)
        acc = ok / max(1, len(items))
        print(f"[bench] {name}: {ok}/{len(items)} = {acc*100:.2f}% ({time.time()-t:.0f}s)", flush=True)
        return acc, {c: {"n": v["n"], "acc": round(v["ok"] / max(1, v["n"]), 4)} for c, v in by_cat.items()}

    f_acc, f_by = run_set(formula, lambda r: r["answer"], False, "formula_dev80")
    d_acc, d_by = run_set(dev60, lambda r: r["answer"], False, "dev60")
    r2_acc, r2_by = run_set(r2, lambda r: r["answer"], True, "retry24")
    c_items = []
    for it in confirm:
        m = re.search(r"Answer:\s*([^\n]+)", it.get("prompt", ""))
        c_items.append({"question": it["question"], "answer": m.group(1).strip() if m else ""})
    c_acc, c_by = run_set(c_items, lambda r: r["answer"], True, "confirm24")

    # keyword recall: run tool pipeline once, use code ops, fallback to question keywords
    kw_expected = [it for it in kw if str(it.get("expected_keyword", "")).strip().lower() not in ("", "none")]
    hits = 0
    t = time.time()
    for i, it in enumerate(kw):
        q = it["question"]
        ctx = runner.enc("<|user|>" + user_text(q) + "<|end|><|assistant|>")
        g, txt = runner.generate(ctx, 192)
        code = extract_python_block(txt)
        ops = expr_ops_from_code(code) if code else None
        pred = keyword_label(q, ops)
        exp = str(it.get("expected_keyword", "none")).strip().lower()
        if exp in ("", "none"):
            continue
        if kw_hit(it.get("expected_keyword", "none"), pred):
            hits += 1
        if (i + 1) % 25 == 0:
            print(f"[bench] keyword: {i+1}/{len(kw)} ({time.time()-t:.0f}s)", flush=True)
    kw_acc = hits / max(1, len(kw_expected))
    print(f"[bench] keyword165: {hits}/{len(kw_expected)} = {kw_acc*100:.2f}% ({time.time()-t:.0f}s)", flush=True)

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
            "formula_by_cat": f_by,
            "dev_by_cat": d_by,
            "retry_by_cat": r2_by,
            "confirm_by_cat": c_by,
            "keyword_full": {"n": len(kw), "expected_kw_n": len(kw_expected), "expected_kw_hit": hits,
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
    print(f"[bench] TOTAL {result['overall_score']} -> {args.out} ({result['eval_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
