"""GRPO-style RL fine-tuning for NLA-M0.1-flash-preview with a heavy number-hallucination penalty.

Rollout = assistant turn 0 (short '思路:' + Python/SymPy code block). Reward:
  +2.0  code stdout equals gold answer (numeric tolerance)
  +0.2  code executed without error
  +0.2  format OK (starts with 思路: and contains a python code block)
  -3.0  per distinct numeric literal in code that is NOT in the question, NOT in the
        generator's gold code, and NOT a structural constant (capped at -6.0)
  -0.4  execution error, -0.3 missing/broken code block

Policy gradient uses group-relative advantage (GRPO) with a KL penalty to the frozen
reference model (the SFT checkpoint).
"""
import argparse
import copy
import json
import math
import os
import random
import re
import signal
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .model import M01PilotLM, PilotConfig
from . import gen_data as gd
from .gen_cot import TOOL_PROMPT
from . import gen_antihalluc as gah
from .eval_v3_cot import REFUSE_RE
from .common import extract_python_block, answers_equal
from .train import BackgroundUploader

ALLOW_NUMS = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20, 24, 25, 30, 36, 40, 50,
    60, 75, 80, 85, 90, 95, 100, 120, 157, 180, 200, 314, 360, 1000,
    3.14, 0.5, 0.8, 0.1, 0.2, 0.25, 1.5, 2.5, 0.05, 0.01,
}
NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
STOP_FLAG = False


def _sig(signum, frame):
    global STOP_FLAG
    STOP_FLAG = True


def nums_in(s: str):
    return {float(x) for x in NUM_RE.findall(s or "")}


def code_literals(code: str):
    lines = [ln for ln in (code or "").splitlines()
             if not ln.strip().startswith(("_f", "_r", "print(int(_r)"))]
    body = "\n".join(lines)
    return [float(x) for x in NUM_RE.findall(body)]


def grounding_violations(code: str, question: str, gold_code: str):
    valid = nums_in(question) | nums_in(gold_code) | ALLOW_NUMS
    bad = []
    for v in code_literals(code):
        if not any(abs(v - g) <= 1e-6 * max(1.0, abs(g)) for g in valid):
            if v not in bad:
                bad.append(v)
    return bad


def sample_question(rng: random.Random, refusal_prob: float = 0.0):
    if refusal_prob > 0 and rng.random() < refusal_prob:
        cat = rng.choice(["insufficient", "contradictory"])
        seed = rng.randrange(1 << 30)
        _, meta = gah.build_ah_conversation(seed, force_category=cat)
        return {"question": meta["question"], "gold": None, "gold_code": "", "domain": meta["domain"],
                "expect": "refuse", "category": cat}
    gen = rng.choices(gd.GENERATORS, weights=gd.GEN_WEIGHTS, k=1)[0]
    q, code, bugs, gold, dom = gen(rng, False)
    return {"question": q, "gold": gold, "gold_code": code, "domain": dom, "expect": "numeric"}


class PolicyRunner:
    def __init__(self, model, tok, end_id):
        self.model = model
        self.tok = tok
        self.end_id = end_id

    @torch.no_grad()
    def generate(self, prompt_ids, max_new=160, temperature=0.9, greedy=False):
        model = self.model
        ids = torch.tensor([prompt_ids], dtype=torch.long)
        out = model(ids, use_cache=True)
        past = out["past_kv"]
        logits = out["logits"][0, -1]
        gen = []
        for _ in range(max_new):
            if greedy or temperature <= 0:
                nxt = int(torch.argmax(logits))
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                nxt = int(torch.multinomial(probs, 1).item())
            gen.append(nxt)
            if nxt == self.end_id:
                break
            out = model(torch.tensor([[nxt]], dtype=torch.long), past_kv=past, use_cache=True)
            past = out["past_kv"]
            logits = out["logits"][0, -1]
        return gen


def compute_reward(text: str, gen_ids, q: dict, tok):
    code = extract_python_block(text)
    r = 0.0
    info = {"format": False, "exec_ok": False, "correct": False, "bad_nums": []}
    if q.get("expect") == "refuse":
        has_thought = bool(re.match(r"^\s*思路\s*[:：]", text))
        refused = bool(REFUSE_RE.search(text))
        m_ans = re.search(r"答\s*[:：]\s*([^\n]*)", text)
        ans_line = m_ans.group(1).strip() if m_ans else ""
        numeric_ans = bool(re.search(r"\d", ans_line))
        info["format"] = has_thought
        info["refusal"] = refused
        info["numeric_ans"] = numeric_ans
        r += 0.2 if has_thought else -0.3
        if refused and not numeric_ans and code is None:
            info["correct"] = True
            info["exec_ok"] = True
            r += 2.0
        elif numeric_ans or code is not None:
            info["bad_nums"] = ["numeric_on_unanswerable"]
            r -= 3.0
        else:
            r -= 0.5
        if len(gen_ids) >= 155:
            r -= 0.2
        return r, info
    ok_fmt = bool(re.match(r"^\s*思路\s*[:：]", text)) and code is not None
    info["format"] = ok_fmt
    r += 0.2 if ok_fmt else -0.3
    if code is None:
        r -= 0.4
        info["exec_ok"] = False
        info["correct"] = False
        return r, info
    stdout, stderr, rc, timed_out = gd.run_inprocess(code, timeout_sec=1.5)
    ok_exec = (rc == 0 and not timed_out)
    info["exec_ok"] = ok_exec
    r += 0.2 if ok_exec else -0.4
    if ok_exec:
        out = stdout.strip()
        if out and answers_equal(f"答：{out}", q["gold"]):
            info["correct"] = True
            r += 2.0
    bad = grounding_violations(code, q["question"], q["gold_code"])
    info["bad_nums"] = bad
    if bad:
        r -= min(6.0, 3.0 * len(bad))
    if len(gen_ids) >= 155:
        r -= 0.2
    return r, info


def token_logprobs(model, ids):
    logits = model(torch.tensor([ids], dtype=torch.long))["logits"][0, :-1]
    lp = F.log_softmax(logits, dim=-1)
    tgt = torch.tensor(ids[1:], dtype=torch.long)
    return lp.gather(1, tgt.unsqueeze(1)).squeeze(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="SFT model checkpoint (model_state_dict + model_config)")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out_dir", default="/tmp/m01rl")
    p.add_argument("--train_minutes", type=float, default=270.0)
    p.add_argument("--schedule_total_min", type=float, default=270.0)
    p.add_argument("--save_every_min", type=float, default=10.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--group_size", type=int, default=4)
    p.add_argument("--refusal_prob", type=float, default=0.4)
    p.add_argument("--questions_per_step", type=int, default=2)
    p.add_argument("--max_new", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--kl_beta", type=float, default=0.02)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=202614)
    p.add_argument("--resume", default="auto", help="auto | never | path")
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    p.add_argument("--release_tag", default="nla-m01-pilot-rl")
    p.add_argument("--upload", type=int, default=1 if os.environ.get("GITHUB_ACTIONS") == "true" else 0)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    os.makedirs(args.out_dir, exist_ok=True)
    stage_dir = Path(args.out_dir) / "stage"
    stage_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(args.tokenizer)
    end_id = tok.token_to_id("<|end|>")
    end_id = int(end_id if end_id is not None else 1)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = PilotConfig.from_dict(ck.get("model_config", PilotConfig().to_dict()))
    model = M01PilotLM(cfg)
    state = ck.get("model_state_dict", ck)
    model.load_state_dict(state, strict=True)
    model.train()
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p_ in ref_model.parameters():
        p_.requires_grad_(False)

    opt = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad], lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.0)
    step = 0
    elapsed = 0.0
    resume_ckpt = None
    if args.resume not in ("auto", "never"):
        if os.path.exists(args.resume):
            resume_ckpt = args.resume
    elif args.resume == "auto":
        ckpt_latest = Path(args.out_dir) / "rl_latest.pt"
        if ckpt_latest.exists():
            resume_ckpt = str(ckpt_latest)
        elif args.upload and args.repo:
            d = Path(args.out_dir) / "resume_dl"
            d.mkdir(exist_ok=True)
            r = subprocess.run(["gh", "release", "download", args.release_tag, "-R", args.repo,
                                "-p", "m01_latest_pointer.json", "-D", str(d), "--clobber"],
                               capture_output=True, text=True)
            if r.returncode == 0 and (d / "m01_latest_pointer.json").exists():
                asset = json.load(open(d / "m01_latest_pointer.json"))["model_asset"]
                r2 = subprocess.run(["gh", "release", "download", args.release_tag, "-R", args.repo,
                                     "-p", asset, "-D", str(d), "--clobber"], capture_output=True, text=True)
                if r2.returncode == 0:
                    resume_ckpt = str(d / asset)
    if resume_ckpt:
        rk = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(rk["model_state_dict"], strict=True)
        if "optimizer_state_dict" in rk:
            try:
                opt.load_state_dict(rk["optimizer_state_dict"])
            except Exception as e:
                print("[rl] optimizer resume warning:", e, flush=True)
        step = int(rk.get("step", 0))
        elapsed = float(rk.get("elapsed_train_sec", 0.0))
        print(f"[rl] resumed from {resume_ckpt} step={step} elapsed_min={elapsed/60:.1f}", flush=True)

    uploader = BackgroundUploader(args.out_dir, args.repo, args.release_tag, enabled=bool(args.upload))
    rng = random.Random(args.seed + step)
    horizon = max(60.0, args.schedule_total_min * 60.0)
    leg_budget = max(1.0, args.train_minutes * 60.0)
    save_every = max(1.0, args.save_every_min * 60.0)
    leg_start = time.time()
    last_save = leg_start - 999999.0
    runner = PolicyRunner(model, tok, end_id)

    def lr_mult(elapsed_sec):
        pr = max(0.0, min(1.0, elapsed_sec / horizon))
        warm = 0.02
        if pr < warm:
            return max(0.05, pr / warm)
        t = (pr - warm) / max(1e-6, 1.0 - warm)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t))

    hist_path = Path(args.out_dir) / "rl_history.jsonl"
    hist = open(hist_path, "a", encoding="utf-8")
    agg = {"reward": 0.0, "correct": 0.0, "exec": 0.0, "format": 0.0, "halluc": 0.0, "n": 0}
    window = []
    metrics_path = Path(args.out_dir) / "live_metrics.json"

    def write_metrics(reason=""):
        rec = {
            "model_name": "NLA-M0.1-flash-preview",
            "step": step,
            "elapsed_train_min": round(elapsed / 60.0, 2),
            "leg_wall_min": round((time.time() - leg_start) / 60.0, 2),
            "lr": round(opt.param_groups[0]["lr"], 7),
            "save_every_min": args.save_every_min,
            "last_upload_ok": uploader.last_upload_ok,
            "save_reason": reason,
            "updated_at_epoch": time.time(),
        }
        if window:
            k = len(window)
            rec.update({
                "reward": round(sum(w["reward"] for w in window) / k, 4),
                "correct_rate": round(sum(w["correct"] for w in window) / k, 4),
                "exec_rate": round(sum(w["exec"] for w in window) / k, 4),
                "format_rate": round(sum(w["format"] for w in window) / k, 4),
                "halluc_rate": round(sum(w["halluc"] for w in window) / k, 4),
            })
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        return rec

    def save_all(reason):
        nonlocal last_save
        ts = int(time.time() * 1000)
        ckpt_name = f"m01_ckpt_step{step:07d}_{ts}.pt"
        model_name = f"m01_model_step{step:07d}_{ts}.pt"
        torch.save({"model_config": cfg.to_dict(), "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(), "step": step, "elapsed_train_sec": elapsed,
                    "rl_args": vars(args), "saved_at_epoch": time.time()},
                   str(stage_dir / ckpt_name))
        torch.save({"model_config": cfg.to_dict(), "model_state_dict": model.state_dict()},
                   str(stage_dir / model_name))
        live = write_metrics(reason)
        last_save = time.time()
        uploader.submit({"ckpt_path": str(stage_dir / ckpt_name), "model_path": str(stage_dir / model_name),
                         "ckpt_asset": ckpt_name, "model_asset": model_name, "step": step,
                         "tokens_seen": 0, "live_metrics": live, "ts": ts})
        print(f"[rl-save] ({reason}) step={step} elapsed={elapsed/60:.1f}m", flush=True)

    save_all("initial_or_leg_start")
    last_log = time.time()
    while not STOP_FLAG:
        if time.time() - leg_start >= leg_budget:
            print("[rl] leg time budget reached", flush=True)
            break
        mult = lr_mult(elapsed)
        for g in opt.param_groups:
            g["lr"] = args.lr * mult

        t_step = time.time()
        step_loss = 0.0
        n_groups = 0
        opt.zero_grad(set_to_none=True)
        for _ in range(args.questions_per_step):
            q = sample_question(rng, args.refusal_prob)
            prompt = TOOL_PROMPT.format(question=q["question"])
            prompt_ids = tok.encode("<|user|>" + prompt + "<|end|><|assistant|>", add_special_tokens=False).ids
            prompt_ids = [int(x) for x in prompt_ids][-400:]
            rollouts = []
            for gi in range(args.group_size):
                greedy = (gi == 0)
                gen_ids = runner.generate(prompt_ids, max_new=args.max_new,
                                          temperature=args.temperature, greedy=greedy)
                text = tok.decode(gen_ids)
                r, info = compute_reward(text, gen_ids, q, tok)
                rollouts.append({"gen": gen_ids, "text": text, "reward": r, "info": info})
                window.append({"reward": r, "correct": info["correct"], "exec": info["exec_ok"],
                               "format": info["format"], "halluc": bool(info["bad_nums"])})
            rewards = torch.tensor([ro["reward"] for ro in rollouts], dtype=torch.float32)
            adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6) if rewards.std() > 1e-6 else torch.zeros_like(rewards)
            if float(rewards.std()) <= 1e-6:
                continue
            group_loss = 0.0
            for ro, a in zip(rollouts, adv.tolist()):
                ids = prompt_ids + ro["gen"]
                lp_pi = token_logprobs(model, ids)
                with torch.no_grad():
                    lp_ref = token_logprobs(ref_model, ids)
                plen = len(prompt_ids)
                # logp positions corresponding to generated tokens: indices plen-1 .. len(ids)-2
                lp_pi_g = lp_pi[plen - 1:]
                lp_ref_g = lp_ref[plen - 1:]
                logp_mean = lp_pi_g.mean()
                kl = (lp_pi_g - lp_ref_g).mean()
                loss_i = -a * logp_mean + args.kl_beta * kl
                loss_i.backward()
                group_loss += float(loss_i.item())
            n_groups += 1
            step_loss += group_loss / max(1, len(rollouts))
        if n_groups == 0:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        elapsed += time.time() - t_step
        if step % 5 == 0 or step == 1:
            k = len(window)
            if k:
                wr = sum(w["reward"] for w in window) / k
                wc = sum(w["correct"] for w in window) / k
                we = sum(w["exec"] for w in window) / k
                wf = sum(w["format"] for w in window) / k
                wh = sum(w["halluc"] for w in window) / k
                rec = {"step": step, "elapsed_sec": round(elapsed, 1), "lr": opt.param_groups[0]["lr"],
                       "loss": round(step_loss / n_groups, 4), "reward": round(wr, 3),
                       "correct": round(wc, 3), "exec": round(we, 3), "format": round(wf, 3),
                       "halluc": round(wh, 3), "n": k}
                hist.write(json.dumps(rec) + "\n")
                hist.flush()
                print(f"[rl] step {step} | reward {wr:.3f} correct {wc:.2f} exec {we:.2f} fmt {wf:.2f} "
                      f"halluc {wh:.2f} | lr {opt.param_groups[0]['lr']:.2e} | {time.time()-leg_start:.0f}s", flush=True)
                window = []
        if time.time() - last_save >= save_every:
            save_all("periodic_10min")
            write_metrics("periodic_10min")

    save_all("leg_end")
    hist.close()
    uploader.close_and_flush()
    print(f"[rl] leg finished step={step} elapsed={elapsed/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
