"""Evaluate a warm-started interleaved-CoT M0.1 checkpoint.

Suites:
  1. interleave_heldout: heldout phrasings across all 15 multi-step families (never in training),
     prompted with INTERLEAVE_TOOL_PROMPT, multi-round tool loop.
  2. single_tool_prompt: heldout single-step problems with the original TOOL_PROMPT
     (checks single-step CoT skills were not forgotten by warm-start SFT).
  3. single_inter_prompt: heldout single-step problems with INTERLEAVE_TOOL_PROMPT
     (measures over-stepping rate on simple tasks under the new prompt).

Also exports raw multi-step traces so a human can inspect thoughts, code and answers on GitHub.
"""
import argparse
import json
import os
import random
import time
from fractions import Fraction

import torch
from tokenizers import Tokenizer

from .model import M01PilotLM, PilotConfig
from .common import END_ID, parse_numbers, run_code_sandbox, extract_python_block
from .gen_cot import TOOL_PROMPT, build_cot_conversation
from .gen_cot_interleaved import INTERLEAVE_TOOL_PROMPT, _assemble_interleaved, _FAMILY_FUNCS
from .eval_v3_cot import extract_answer, valid_numeric_answer


def strict_numbers_equal(ans_text: str, gold_text: str) -> bool:
    """Require the FULL numeric tuple to match (avoids '40, 96' passing for gold '96')."""
    p = parse_numbers(ans_text or "")
    g = parse_numbers(gold_text or "")
    if not p or len(p) != len(g):
        return False
    tol = Fraction(1, 10000)
    for a, b in zip(p, g):
        if abs(a - b) > tol * max(Fraction(1), abs(b)):
            return False
    return True


class InterleaveRunner:
    def __init__(self, ckpt_path, tok_path, threads=4, ctx_limit=1024, max_new=224, max_tool_calls=6):
        torch.set_num_threads(threads)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = PilotConfig.from_dict(ck.get("model_config", PilotConfig().to_dict()))
        cfg.max_seq_len = max(int(cfg.max_seq_len), int(ctx_limit))
        self.model = M01PilotLM(cfg)
        self.model.load_state_dict(ck.get("model_state_dict", ck), strict=True)
        self.model.eval()
        self.tok = Tokenizer.from_file(tok_path)
        self.end_id = int(self.tok.token_to_id("<|end|>") if self.tok.token_to_id("<|end|>") is not None else END_ID)
        self.pad_id = int(self.tok.token_to_id("<|pad|>") if self.tok.token_to_id("<|pad|>") is not None else 0)
        self.ctx_limit = int(ctx_limit)
        self.max_new = int(max_new)
        self.max_tool_calls = int(max_tool_calls)

    def enc(self, s):
        return [int(x) for x in self.tok.encode(s, add_special_tokens=False).ids]

    @torch.no_grad()
    def generate(self, ctx):
        limit = max(8, min(self.max_new, self.ctx_limit - len(ctx)))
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

    def run(self, question: str, prompt_template: str):
        head = self.enc("<|user|>" + prompt_template.format(question=question) + "<|end|><|assistant|>")
        blocks = []  # each completed tool exchange: assistant body + <|end|> + <|tool|>fb<|end|><|assistant|>
        steps = []
        last_ok_out = ""
        last_ok = False
        ever_failed = False
        final_text = ""
        finish_reason = "answer"

        max_turns = self.max_tool_calls + 2
        for turn in range(max_turns):
            ctx = list(head)
            for b in blocks:
                ctx.extend(b)
            while blocks and len(ctx) > self.ctx_limit - self.max_new:
                blocks.pop(0)
                ctx = list(head)
                for b in blocks:
                    ctx.extend(b)

            g, txt = self.generate(ctx)
            code = extract_python_block(txt)
            tool_calls_so_far = sum(1 for s in steps if s["executed"])
            if code is not None and tool_calls_so_far >= self.max_tool_calls:
                final_text = txt
                finish_reason = "max_tool_calls"
                break

            if code is None:
                final_text = txt
                finish_reason = "answer"
                break

            fb, ok, timed_out = run_code_sandbox(code, timeout=4.0)
            out_val = fb[len("输出: "):].strip() if fb.startswith("输出: ") and ok else ""
            thought = ""
            first_line = (txt or "").strip().splitlines()
            if first_line and first_line[0].strip().startswith(("思路", "思考")):
                thought = first_line[0].strip()
            steps.append({
                "turn": turn,
                "thought": thought,
                "code": code,
                "executed": True,
                "ok": bool(ok),
                "timed_out": bool(timed_out),
                "feedback": fb,
                "raw_assistant": txt[:600],
            })
            if ok:
                last_ok_out = out_val
                last_ok = True
            else:
                ever_failed = True
            blocks.append(g + [self.end_id] + self.enc(f"<|tool|>{fb}<|end|><|assistant|>"))
        else:
            finish_reason = "max_turns"

        ans = extract_answer(final_text)
        fallback = False
        if (not valid_numeric_answer(ans)) and valid_numeric_answer(last_ok_out):
            ans = last_ok_out.strip()
            fallback = True
        if not valid_numeric_answer(ans):
            ans = None
        last_stdout_match = bool(ans is not None and last_ok_out and strict_numbers_equal(ans, last_ok_out))
        return {
            "answer": ans,
            "final_text": final_text[:500],
            "last_ok_out": last_ok_out[:120],
            "last_stdout_match": last_stdout_match,
            "fallback_to_stdout": fallback,
            "n_tool_calls": sum(1 for s in steps if s["executed"]),
            "n_failed_tools": sum(1 for s in steps if s["executed"] and not s["ok"]),
            "ever_failed": ever_failed,
            "last_ok": last_ok,
            "finish_reason": finish_reason,
            "steps": steps,
        }


def _gold_of_single(meta):
    return meta.get("gold")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--samples-out", default=None)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--ctx-limit", type=int, default=1024)
    p.add_argument("--max-new", type=int, default=224)
    p.add_argument("--max-tool-calls", type=int, default=6)
    p.add_argument("--interleave-n", type=int, default=120)
    p.add_argument("--single-n", type=int, default=40)
    p.add_argument("--single-inter-n", type=int, default=30)
    args = p.parse_args()

    t0 = time.time()
    runner = InterleaveRunner(args.ckpt, args.tokenizer, args.threads, args.ctx_limit, args.max_new, args.max_tool_calls)

    inter_items = []
    for i in range(args.interleave_n):
        fi = i % len(_FAMILY_FUNCS)
        seed = 910003 + i * 7919
        _, meta = _assemble_interleaved(seed, random.Random(seed), heldout=True, force_family_idx=fi)
        inter_items.append(meta)

    single_items = []
    s_seed = 720007
    while len(single_items) < max(args.single_n, args.single_inter_n):
        _, meta = build_cot_conversation(s_seed, heldout=True)
        s_seed += 13
        if meta.get("mode") in ("tool", "repair"):
            single_items.append(meta)

    out = {"model": "NLA-M0.1-flash-preview (Interleaved CoT)", "ckpt": os.path.basename(args.ckpt),
           "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    # 1. Multi-step heldout under interleave prompt
    recs, fam_stats = [], {}
    trace_samples = []
    for k, meta in enumerate(inter_items):
        r = runner.run(meta["question"], INTERLEAVE_TOOL_PROMPT)
        ok = strict_numbers_equal(r["answer"], str(meta["gold"]))
        rec = {
            "domain": meta["domain"], "question": meta["question"], "gold": str(meta["gold"]),
            "answer": r["answer"], "ok": bool(ok), "gold_steps": meta["n_steps"],
            "n_tool_calls": r["n_tool_calls"], "n_failed_tools": r["n_failed_tools"],
            "last_stdout_match": r["last_stdout_match"], "fallback_to_stdout": r["fallback_to_stdout"],
            "finish_reason": r["finish_reason"], "final_text": r["final_text"],
        }
        recs.append(rec)
        fs = fam_stats.setdefault(meta["domain"], {"n": 0, "ok": 0})
        fs["n"] += 1
        fs["ok"] += int(ok)
        if k < 12:
            trace_samples.append({
                "question": meta["question"], "gold": str(meta["gold"]),
                "predicted": r["answer"], "ok": bool(ok),
                "gold_steps": meta["n_steps"], "n_tool_calls": r["n_tool_calls"],
                "finish_reason": r["finish_reason"], "steps": r["steps"], "final_text": r["final_text"],
            })
        if (k + 1) % 20 == 0 or k + 1 == len(inter_items):
            acc = sum(x["ok"] for x in recs) / len(recs) * 100
            print(f"[eval-inter] heldout {k+1}/{len(inter_items)} acc={acc:.1f}% elapsed={time.time()-t0:.0f}s", flush=True)

    inter_acc = sum(x["ok"] for x in recs) / max(1, len(recs))

    # 2. Single-step regression on original TOOL_PROMPT
    s1 = []
    for meta in single_items[:args.single_n]:
        r = runner.run(meta["question"], TOOL_PROMPT)
        ok = strict_numbers_equal(r["answer"], _gold_of_single(meta))
        s1.append({"question": meta["question"], "gold": str(meta["gold"]), "answer": r["answer"],
                   "ok": bool(ok), "n_tool_calls": r["n_tool_calls"]})
        if len(s1) % 10 == 0:
            print(f"[eval-inter] single(orig prompt) {len(s1)}/{args.single_n} ok={sum(x['ok'] for x in s1)}", flush=True)
    s1_acc = sum(x["ok"] for x in s1) / max(1, len(s1))

    # 3. Single-step over-stepping under INTERLEAVE_TOOL_PROMPT
    s2 = []
    for meta in single_items[:args.single_inter_n]:
        r = runner.run(meta["question"], INTERLEAVE_TOOL_PROMPT)
        ok = strict_numbers_equal(r["answer"], _gold_of_single(meta))
        # Over-step: more successful tool calls than expected for a single-step task (ignoring repair retries).
        overstep = r["n_tool_calls"] > (2 if r["ever_failed"] else 1)
        s2.append({"question": meta["question"], "gold": str(meta["gold"]), "answer": r["answer"],
                   "ok": bool(ok), "n_tool_calls": r["n_tool_calls"], "overstep": bool(overstep)})
    s2_acc = sum(x["ok"] for x in s2) / max(1, len(s2))
    overstep_rate = sum(x["overstep"] for x in s2) / max(1, len(s2))

    metrics = {
        "interleave_heldout_acc": round(inter_acc * 100, 2),
        "interleave_n": len(recs),
        "interleave_stdout_agree_rate": round(sum(x["last_stdout_match"] for x in recs) / max(1, len(recs)) * 100, 2),
        "interleave_clean_answer_finish_rate": round(sum(x["finish_reason"] == "answer" for x in recs) / max(1, len(recs)) * 100, 2),
        "interleave_avg_tool_calls": round(sum(x["n_tool_calls"] for x in recs) / max(1, len(recs)), 2),
        "single_orig_prompt_acc": round(s1_acc * 100, 2),
        "single_orig_prompt_n": len(s1),
        "single_inter_prompt_acc": round(s2_acc * 100, 2),
        "single_inter_prompt_n": len(s2),
        "single_overstep_rate": round(overstep_rate * 100, 2),
        "eval_wall_sec": round(time.time() - t0, 1),
    }
    out["metrics"] = metrics
    out["interleave_by_family"] = {
        k: {"n": v["n"], "ok": v["ok"], "acc": round(v["ok"] / max(1, v["n"]) * 100, 1)}
        for k, v in sorted(fam_stats.items())
    }
    out["interleave_items"] = recs
    out["single_orig_prompt_items"] = s1
    out["single_inter_prompt_items"] = s2

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    if args.samples_out:
        with open(args.samples_out, "w", encoding="utf-8") as f:
            json.dump({"metrics": metrics, "traces": trace_samples}, f, ensure_ascii=False, indent=2)
    print("[eval-inter] " + json.dumps(metrics, ensure_ascii=False), flush=True)
    print(f"[eval-inter] saved -> {args.out} ({metrics['eval_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
