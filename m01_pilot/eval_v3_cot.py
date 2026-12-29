"""Evaluate a CoT-SFT M0.1 checkpoint on the 290-point benchmark v3 (cloud-friendly, PyTorch KV-cache)."""
import argparse
import json
import os
import re
import time
from fractions import Fraction

import torch
from tokenizers import Tokenizer

from .model import M01PilotLM, PilotConfig
from .gen_cot import TOOL_PROMPT
from .common import END_ID, extract_python_block, run_code_sandbox

REFUSE_RE = re.compile(
    r"(无法|不能|难以|没法|不好|无从)(确定|计算|求出|判断|得出|解答|回答|算出|求得|求|解)"
    r"|(条件|信息|数据|已知|题目)(不足|不够|不全|缺失|不充分|缺少|未给出|没有给出)"
    r"|(缺少|缺乏|少了|没有给出|未给出)(条件|信息|数据|时间|速度|距离|高度|高|宽|长|面积|条件)"
    r"|无解|不存在|没有实数|不成立|不能构成|无法构成|构不成|不确定|无法判断|无实数"
    r"|cannot be (determined|calculated|found|solved|computed|answered)"
    r"|can't be (determined|calculated|found|solved|computed|answered)"
    r"|cannot (determine|calculate|find|solve|compute|answer)"
    r"|not enough information|insufficient (information|data)|indeterminate|undetermined"
    r"|impossible|no (real )?solution|no such|does not exist|not possible"
    r"|more information (is )?(needed|required)|need more information|missing (information|data)",
    re.IGNORECASE,
)
NUM_TOKEN = r"-?\d+(?:\.\d+)?(?:/-?\d+)?"
NUM_ANS_RE = re.compile(rf"^\s*{NUM_TOKEN}(?:\s*[,，]\s*{NUM_TOKEN})*\s*\.?\s*$")


def valid_numeric_answer(ans):
    if not ans or not isinstance(ans, str):
        return False
    s = ans.strip().replace("，", ",")
    if len(s) > 60 or not NUM_ANS_RE.match(s):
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


def extract_answer(text):
    t = (text or "").replace("<|end|>", " ").strip()
    for marker in ("答：", "答:"):
        idx = t.rfind(marker)
        if idx >= 0:
            rest = [ln.strip() for ln in t[idx + len(marker):].splitlines() if ln.strip()]
            if rest:
                cand = rest[0]
                if valid_numeric_answer(cand):
                    return cand
                m = re.match(rf"^({NUM_TOKEN}(?:\s*[,，]\s*{NUM_TOKEN})*)", cand)
                if m and valid_numeric_answer(m.group(1)):
                    return m.group(1)
                return ""
    if valid_numeric_answer(t):
        return t.strip()
    lines = [ln.strip() for ln in t.splitlines() if ln.strip() and "```" not in ln]
    if lines and valid_numeric_answer(lines[-1]):
        return lines[-1]
    return ""


def parse_num(s):
    if s is None:
        return None
    s = str(s).strip().replace("，", ",").replace(" ", "")
    if not s:
        return None
    s = s.rstrip(".")
    if s.endswith("%") or s.endswith("％"):
        s = s[:-1]
    m = re.search(r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?", s)
    if not m:
        return None
    t = m.group(0)
    try:
        if "/" in t:
            a, b = t.split("/")
            return float(Fraction(a) / Fraction(b))
        return float(Fraction(t))
    except Exception:
        return None


def numeric_match(ans, gold):
    p = parse_num(ans)
    if p is None:
        return False
    g = float(Fraction(str(gold)))
    return abs(p - g) <= max(1e-4, 1e-4 * abs(g))


def grade_item(item, answer, raw_text):
    if item["expect"] == "numeric":
        return numeric_match(answer, item["gold"])
    if parse_num(answer) is not None:
        return False
    return bool(REFUSE_RE.search(raw_text or ""))


class Runner:
    def __init__(self, ckpt_path, tok_path, threads=4):
        torch.set_num_threads(threads)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = PilotConfig.from_dict(ck.get("model_config", PilotConfig().to_dict()))
        self.model = M01PilotLM(cfg)
        self.model.load_state_dict(ck.get("model_state_dict", ck), strict=True)
        self.model.eval()
        self.tok = Tokenizer.from_file(tok_path)
        self.end_id = int(self.tok.token_to_id("<|end|>") or END_ID)
        self.pad_id = int(self.tok.token_to_id("<|pad|>") or 0)

    def enc(self, s):
        return [int(x) for x in self.tok.encode(s, add_special_tokens=False).ids]

    @torch.no_grad()
    def generate(self, ctx, max_new):
        ctx = ctx[-470:]
        limit = min(max_new, max(1, 500 - len(ctx)))
        gen = []
        out = self.model(torch.tensor([ctx], dtype=torch.long), use_cache=True)
        past = out["past_kv"]
        logits = out["logits"][0, -1]
        for _ in range(limit):
            nxt = int(torch.argmax(logits))
            if nxt in (self.end_id, self.pad_id):
                break
            gen.append(nxt)
            out = self.model(torch.tensor([[nxt]], dtype=torch.long), past_kv=past, use_cache=True)
            past = out["past_kv"]
            logits = out["logits"][0, -1]
        return gen, self.tok.decode(gen)

    def pipeline(self, question):
        ctx = self.enc("<|user|>" + TOOL_PROMPT.format(question=question) + "<|end|><|assistant|>")
        last_ok_out = ""
        final_text = ""
        for turn in range(3):
            g, txt = self.generate(ctx, 80 if turn == 2 else 192)
            code = extract_python_block(txt) if turn < 2 else None
            if code is None:
                final_text = txt
                break
            fb, ok, to = run_code_sandbox(code, timeout=2.5)
            if ok:
                last_ok_out = fb[len("输出: "):].strip() if fb.startswith("输出: ") else ""
            ctx = ctx + g + [self.end_id] + self.enc(f"<|tool|>{fb}<|end|><|assistant|>")
        ans = extract_answer(final_text)
        if (not valid_numeric_answer(ans)) and valid_numeric_answer(last_ok_out):
            ans = last_ok_out.strip()
        if not valid_numeric_answer(ans):
            ans = None
        return {"answer": ans, "final_text": final_text, "last_ok_out": last_ok_out}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--bench", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_v3.jsonl"))
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    items = [json.loads(l) for l in open(args.bench, encoding="utf-8") if l.strip()]
    if args.limit:
        items = items[:args.limit]
    runner = Runner(args.ckpt, args.tokenizer, args.threads)
    t0 = time.time()
    recs = []
    for k, it in enumerate(items):
        r = runner.pipeline(it["question"])
        good = grade_item(it, r["answer"], r["final_text"])
        recs.append({"id": it["id"], "section": it["section"], "lang": it["lang"],
                     "topic": it.get("topic") or it.get("halluc_kind"),
                     "question": it["question"], "gold": it["gold"],
                     "answer": r["answer"], "good": bool(good),
                     "final_text": r["final_text"][:400], "last_ok_out": r["last_ok_out"][:120]})
        if (k + 1) % 20 == 0 or k + 1 == len(items):
            print(f"[eval-cot] {k+1}/{len(items)} elapsed={time.time()-t0:.0f}s", flush=True)

    sections = {}
    for sec in ("en", "zh", "hard", "halluc"):
        its = [x for x in recs if x["section"] == sec]
        its_items = [it for it in items if it["section"] == sec]
        pts = sum(it["points"] for it, x in zip(its_items, its) if x["good"])
        maxp = sum(it["points"] for it in its_items)
        sub = {}
        for it, x in zip(its_items, its):
            key = it.get("halluc_kind") or it.get("topic", sec)
            d = sub.setdefault(key, [0, 0])
            d[0] += 1
            d[1] += int(x["good"])
        sections[sec] = {"n": len(its), "n_ok": sum(x["good"] for x in its), "points": pts, "max": maxp,
                         "by_topic": {k: {"n": v[0], "ok": v[1]} for k, v in sub.items()}}
    total = sum(v["points"] for v in sections.values())
    max_total = sum(v["max"] for v in sections.values())
    result = {
        "model": "NLA-M0.1-flash-preview (CoT)",
        "ckpt": os.path.basename(args.ckpt),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "eval_wall_sec": round(time.time() - t0, 1),
        "metrics_display": {
            "英文": sections["en"]["points"], "中文": sections["zh"]["points"],
            "高难": sections["hard"]["points"], "幻觉": sections["halluc"]["points"],
            "总分": total, "满分": max_total,
            "得分率": round(total / max_total * 100, 2),
            "幻觉率": round(1 - sections["halluc"]["points"] / 30.0, 4),
        },
        "sections": sections,
        "items": recs,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("[eval-cot] " + json.dumps(result["metrics_display"], ensure_ascii=False), flush=True)
    print(f"[eval-cot] saved -> {args.out} ({result['eval_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
