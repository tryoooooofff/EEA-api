"""CPU evaluation for NLA-M0.1-flash-preview: paired tool vs direct modes on in-distribution and held-out phrasing.

Produces m01_eval.json with:
- 4 cells (indist/heldout x direct/tool) using the SAME prompt sets per split
- code_block_rate, code_exec_rate, timeout_rate, avg_tool_turns, stdout_copy_acc, foreign_number_ratio
- sample trajectories for manual inspection
"""
import argparse
import json
import os
import time
from fractions import Fraction
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .model import M01PilotLM, PilotConfig
from .common import (
    PAD_ID, END_ID, make_user_text, extract_python_block, run_code_sandbox,
    answers_equal, extract_final_answer_text, last_stdout_numbers, foreign_number_ratio,
    parse_numbers,
)


def seg_encode(tok, s: str):
    return tok.encode(s, add_special_tokens=False).ids


def generate_single(model, tok, prompt_ids, max_new: int) -> list:
    ids = list(prompt_ids)[-760:]
    input_ids = torch.tensor([ids], dtype=torch.long)
    past_kv = None
    out_ids = []
    with torch.no_grad():
        for _ in range(max_new):
            res = model(input_ids, past_kv=past_kv, use_cache=True)
            logits = res["logits"][0, -1, :]
            past_kv = res["past_kv"]
            nxt = int(torch.argmax(logits).item())
            if nxt == END_ID or nxt == PAD_ID:
                break
            out_ids.append(nxt)
            input_ids = torch.tensor([[nxt]], dtype=torch.long)
    return out_ids


def run_tool_episode(model, tok, question: str, max_new_code: int = 192, max_new_answer: int = 80):
    ctx = seg_encode(tok, "<|user|>" + make_user_text(question, True) + "<|end|><|assistant|>")
    steps_log = []
    code_blocks = []
    exec_ok_any = False
    timeout_any = False
    n_tool_exec = 0
    last_ok_nums = []
    foreign_ratios = []
    final_text = ""
    answered_without_code = False

    for turn in range(3):  # up to 2 code turns, 3rd generation forced final answer
        gen_ids = generate_single(model, tok, ctx, max_new=max_new_answer if turn == 2 else max_new_code)
        text = tok.decode(gen_ids)
        code = extract_python_block(text) if turn < 2 else None

        if turn == 0 and code is None:
            final_text = text
            answered_without_code = True
            steps_log.append({"role": "assistant_turn0_direct", "text": text[:600]})
            break

        if code is None or turn == 2:
            final_text = text
            steps_log.append({"role": "assistant_final", "text": text[:600]})
            break

        code_blocks.append(code)
        foreign_ratios.append(foreign_number_ratio(code, question))
        fb, ok, to = run_code_sandbox(code, timeout=2.5)
        n_tool_exec += 1
        exec_ok_any = exec_ok_any or ok
        timeout_any = timeout_any or to
        if ok:
            last_ok_nums = last_stdout_numbers(fb)
        steps_log.append({"role": f"code_turn_{turn}", "code": code[:1500], "tool_feedback": fb})

        # Append <|end|>, tool feedback wrapped with <|tool|>...<|end|>, and next <|assistant|>
        ctx = ctx + gen_ids + [END_ID] + seg_encode(tok, f"<|tool|>{fb}<|end|><|assistant|>")
        if len(ctx) > 780 and turn == 0:
            # Keep context bounded; force final answer on next turn by flagging a final-prompt tail
            ctx = ctx[-780:] + seg_encode(tok, "\n请根据上面的工具返回直接写出最终答案“答：数值”：")
            final_ids = generate_single(model, tok, ctx, max_new=max_new_answer)
            final_text = tok.decode(final_ids)
            steps_log.append({"role": "assistant_forced_final", "text": final_text[:600]})
            break

    pred_nums = parse_numbers(extract_final_answer_text(final_text))
    copy_ok = False
    if last_ok_nums and len(pred_nums) >= len(last_ok_nums):
        tail = pred_nums[-len(last_ok_nums):]
        copy_ok = all(a == b for a, b in zip(tail, last_ok_nums))

    return {
        "final_text": final_text,
        "correct": None,  # filled by caller with gold
        "has_code_block": bool(code_blocks),
        "exec_ok_any": exec_ok_any,
        "timeout_any": timeout_any,
        "n_tool_exec": n_tool_exec,
        "answered_without_code": answered_without_code,
        "stdout_copy_ok": copy_ok if n_tool_exec > 0 else None,
        "foreign_num_ratio": (sum(foreign_ratios) / len(foreign_ratios)) if foreign_ratios else None,
        "steps": steps_log,
    }


COARSE_ORDER = ["eq", "frac", "enum", "geo", "seq", "eng2", "func", "other"]


def coarse_domain(d: str) -> str:
    if d == "eq" or d.startswith("quad"):
        return "eq"
    if d.startswith("frac"):
        return "frac"
    if d.startswith("enum"):
        return "enum"
    if d in ("circle", "tri_area", "trap_area", "cuboid", "rect_sq_para"):
        return "geo"
    if d.startswith("seq"):
        return "seq"
    if d in ("work_eng", "alloc_ratio"):
        return "eng2"
    if d.startswith("func"):
        return "func"
    if d.startswith("word"):
        return "other"
    return d


def run_eval(ckpt_path: str, tokenizer_path: str, test_json: str, out_path: str, per_cell: int = 25, threads: int = 4):
    torch.set_num_threads(threads)
    tok = Tokenizer.from_file(tokenizer_path)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = PilotConfig.from_dict(ck["model_config"])
    model = M01PilotLM(cfg)
    state = ck.get("model_state_dict", ck.get("state_dict", ck))
    model.load_state_dict(state, strict=True)
    model.eval()

    with open(test_json, "r", encoding="utf-8") as f:
        all_prompts = json.load(f)

    # Select paired subset per (split, coarse domain), stratified across fine subdomains
    # (test_prompts uses fine names like eq/quad, frac_work/frac_meet/frac_price, enum_legs/...)
    sub_pools = {}
    for x in all_prompts:
        k = (x["split"], coarse_domain(x["domain"]), x["domain"])
        sub_pools.setdefault(k, []).append(x)

    present_coarse = {k[1] for k in sub_pools}
    coarse_list = [c for c in COARSE_ORDER if c in present_coarse] + sorted(present_coarse - set(COARSE_ORDER))
    selected = []
    for split in ("indist", "heldout"):
        for cdom in coarse_list:
            fine_keys = sorted(k[2] for k in sub_pools if k[0] == split and k[1] == cdom)
            idx_map = {fk: 0 for fk in fine_keys}
            picked = []
            while len(picked) < per_cell and fine_keys:
                progressed = False
                for fk in fine_keys:
                    i = idx_map[fk]
                    arr = sub_pools[(split, cdom, fk)]
                    if i < len(arr) and len(picked) < per_cell:
                        picked.append(arr[i])
                        idx_map[fk] = i + 1
                        progressed = True
                if not progressed:
                    break
            selected.extend(picked)

    cells = {}
    samples = []
    t0 = time.time()

    for split in ("indist", "heldout"):
        items = [x for x in selected if x["split"] == split]
        for mode in ("direct", "tool"):
            key = f"{split}_{mode}"
            st = {
                "n": 0, "correct": 0,
                "has_code_block": 0, "exec_ok_any": 0, "timeout_any": 0,
                "sum_tool_exec": 0, "answered_without_code": 0,
                "copy_n": 0, "copy_ok": 0,
                "foreign_sum": 0.0, "foreign_n": 0,
                "by_domain": {},
            }
            cell_sample_count = 0
            for idx, item in enumerate(items):
                q, gold = item["question"], item["gold"]
                if mode == "direct":
                    prompt_ids = seg_encode(tok, "<|user|>" + make_user_text(q, False) + "<|end|><|assistant|>")
                    gids = generate_single(model, tok, prompt_ids, max_new=80)
                    txt = tok.decode(gids)
                    r = {
                        "final_text": txt,
                        "correct": answers_equal(txt, gold),
                        "has_code_block": False, "exec_ok_any": False, "timeout_any": False,
                        "n_tool_exec": 0, "answered_without_code": True,
                        "stdout_copy_ok": None, "foreign_num_ratio": None,
                        "steps": [{"role": "direct", "text": txt[:500]}],
                    }
                else:
                    r = run_tool_episode(model, tok, q)
                    r["correct"] = answers_equal(r["final_text"], gold)

                st["n"] += 1
                st["correct"] += int(r["correct"])
                st["has_code_block"] += int(r["has_code_block"])
                st["exec_ok_any"] += int(r["exec_ok_any"])
                st["timeout_any"] += int(r["timeout_any"])
                st["sum_tool_exec"] += r["n_tool_exec"]
                st["answered_without_code"] += int(r["answered_without_code"])
                if r["stdout_copy_ok"] is not None:
                    st["copy_n"] += 1
                    st["copy_ok"] += int(r["stdout_copy_ok"])
                if r["foreign_num_ratio"] is not None:
                    st["foreign_sum"] += r["foreign_num_ratio"]
                    st["foreign_n"] += 1

                d_st = st["by_domain"].setdefault(item["domain"], {"n": 0, "correct": 0, "exec_ok": 0})
                d_st["n"] += 1
                d_st["correct"] += int(r["correct"])
                d_st["exec_ok"] += int(r["exec_ok_any"])

                sample_cap = 16 if mode == "tool" else 4
                if cell_sample_count < sample_cap:
                    cell_sample_count += 1
                    samples.append({
                        "cell": key, "domain": item["domain"], "split": split,
                        "question": q, "gold": gold, "final_text": r["final_text"],
                        "correct": r["correct"], "steps": r["steps"][:5],
                    })
                if (idx + 1) % 10 == 0:
                    print(f"[eval] {key}: {idx+1}/{len(items)} | acc so far {st['correct']/(idx+1):.3f}", flush=True)

            n = max(1, st["n"])
            summary = {
                "n": st["n"],
                "answer_acc": round(st["correct"] / n, 4),
                "code_block_rate": round(st["has_code_block"] / n, 4) if mode == "tool" else None,
                "code_exec_rate": round(st["exec_ok_any"] / n, 4) if mode == "tool" else None,
                "timeout_rate": round(st["timeout_any"] / n, 4) if mode == "tool" else None,
                "avg_tool_exec": round(st["sum_tool_exec"] / n, 3) if mode == "tool" else 0.0,
                "answered_without_code_rate": round(st["answered_without_code"] / n, 4) if mode == "tool" else None,
                "stdout_copy_acc_when_tool_ok": round(st["copy_ok"] / st["copy_n"], 4) if st["copy_n"] else None,
                "mean_foreign_number_ratio": round(st["foreign_sum"] / st["foreign_n"], 4) if st["foreign_n"] else None,
                "by_domain": {
                    d: {
                        "n": v["n"],
                        "answer_acc": round(v["correct"] / max(1, v["n"]), 4),
                        "exec_ok_rate": round(v["exec_ok"] / max(1, v["n"]), 4) if mode == "tool" else None,
                    }
                    for d, v in st["by_domain"].items()
                },
            }
            c_agg = {}
            for d_name, dv in st["by_domain"].items():
                ca = c_agg.setdefault(coarse_domain(d_name), {"n": 0, "correct": 0, "exec_ok": 0})
                ca["n"] += dv["n"]
                ca["correct"] += dv["correct"]
                ca["exec_ok"] += dv["exec_ok"]
            summary["by_coarse_domain"] = {
                cd: {
                    "n": cv["n"],
                    "answer_acc": round(cv["correct"] / max(1, cv["n"]), 4),
                    "exec_ok_rate": round(cv["exec_ok"] / max(1, cv["n"]), 4) if mode == "tool" else None,
                }
                for cd, cv in c_agg.items()
            }
            cells[key] = summary
            print(f"[eval] CELL {key}: {json.dumps(summary, ensure_ascii=False)}", flush=True)

    result = {
        "model": "NLA-M0.1-flash-preview",
        "checkpoint": os.path.basename(ckpt_path),
        "eval_wall_sec": round(time.time() - t0, 1),
        "per_cell_per_domain": per_cell,
        "coarse_domains": coarse_list,
        "cells": cells,
        "samples": samples,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[eval] Saved {out_path} (took {result['eval_wall_sec']}s)", flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--test_json", required=True)
    p.add_argument("--out", default="/tmp/m01_eval.json")
    p.add_argument("--per_cell", type=int, default=25, help="Prompts per (split, domain) cell")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    run_eval(args.ckpt, args.tokenizer, args.test_json, args.out, args.per_cell, args.threads)


if __name__ == "__main__":
    main()
