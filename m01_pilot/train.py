"""CPU training loop for NLA-M0.1-flash-preview with wall-clock periodic checkpointing.

Key features:
- Atomic local checkpointing every --save_every_min minutes (default 10) PLUS an immediate initial save.
- Background non-blocking upload to a GitHub Release (single worker thread, never stalls training).
- Exact resume of model, AdamW states, LR clock, data permutation/cursor, and RNG states.
- Cosine LR decay driven by cumulative training seconds (works across relay legs).
- SIGTERM/SIGINT graceful handler: saves and flushes latest checkpoint before exiting.
"""
import argparse
import json
import math
import os
import random
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .model import M01PilotLM, PilotConfig
from .common import DATA_VERSION, MODEL_DISPLAY_NAME


STOP_EVENT = threading.Event()


def _sig_handler(signum, frame):
    print(f"[train] Received signal {signum}, will stop after current step and save...", flush=True)
    STOP_EVENT.set()


def ensure_release(repo: str, tag: str):
    if not tag or not repo:
        return
    chk = subprocess.run(["gh", "release", "view", tag, "-R", repo], capture_output=True, text=True)
    if chk.returncode != 0:
        subprocess.run(
            [
                "gh", "release", "create", tag, "-R", repo,
                "--title", f"{MODEL_DISPLAY_NAME} (20M CPU pilot)",
                "--notes",
                "Auto-managed checkpoint release for NLA-M0.1-flash-preview (20M CPU pilot). "
                "Research preview only, NOT a production model. "
                "`m01_ckpt_latest.pt` is the resumable training state; `m01_model_latest.pt` is inference weights.",
            ],
            capture_output=True, text=True,
        )


class BackgroundUploader:
    """Single background thread uploading the newest staged snapshot; skips stale intermediate uploads."""

    def __init__(self, out_dir: str, repo: str, tag: str, enabled: bool):
        self.stage_dir = Path(out_dir) / "stage"
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.repo = repo
        self.tag = tag
        self.enabled = enabled and bool(repo and tag)
        self.cv = threading.Condition()
        self.dirty = False
        self.closed = False
        self.last_upload_ok = None
        self.last_upload_ts = 0.0
        self.last_error = ""
        if self.enabled:
            ensure_release(repo, tag)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self):
        with self.cv:
            self.dirty = True
            self.cv.notify()

    def _do_upload(self):
        files = [
            self.stage_dir / "m01_ckpt_latest.pt",
            self.stage_dir / "m01_model_latest.pt",
            self.stage_dir / "live_metrics.json",
            self.stage_dir / "train_history.jsonl",
        ]
        existing = [str(f) for f in files if f.exists()]
        if not existing or not self.enabled:
            self.last_upload_ok = True
            self.last_upload_ts = time.time()
            return
        cmd = ["gh", "release", "upload", self.tag, "-R", self.repo, "--clobber"] + existing
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            if p.returncode == 0:
                self.last_upload_ok = True
                self.last_upload_ts = time.time()
                self.last_error = ""
                print(f"[sync] Uploaded checkpoint to release {self.tag} at {time.strftime('%H:%M:%S')}", flush=True)
            else:
                self.last_error = (p.stderr or p.stdout)[-300:]
                print(f"[sync] Upload warning: {self.last_error}", flush=True)
        except Exception as e:
            self.last_error = str(e)
            print(f"[sync] Upload exception: {e}", flush=True)

    def _run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.dirty or self.closed, timeout=60)
                should_close = self.closed
                self.dirty = False
            self._do_upload()
            if should_close:
                break

    def close_and_flush(self, timeout: float = 240.0):
        with self.cv:
            self.closed = True
            self.dirty = True
            self.cv.notify()
        self.thread.join(timeout=timeout)


def lr_multiplier(elapsed_sec: float, total_horizon_sec: float, warmup_ratio: float = 0.03, min_ratio: float = 0.1) -> float:
    p = max(0.0, min(1.0, elapsed_sec / max(1.0, total_horizon_sec)))
    if p < warmup_ratio:
        return max(0.05, p / warmup_ratio)
    t = (p - warmup_ratio) / max(1e-9, 1.0 - warmup_ratio)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))
    return min_ratio + (1.0 - min_ratio) * cosine


class BlockLoader:
    def __init__(self, data_dir: str, seq_len: int, micro_batch: int):
        with open(Path(data_dir) / "data_manifest.json", "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        if self.manifest.get("data_version") != DATA_VERSION:
            raise RuntimeError(f"Data version mismatch: {self.manifest.get('data_version')} != {DATA_VERSION}")
        num_blocks = int(self.manifest["num_blocks"])
        self.seq_len = seq_len
        self.ids = np.memmap(Path(data_dir) / "train_ids.bin", dtype=np.uint16, mode="r").reshape(-1, seq_len)
        self.mask = np.memmap(Path(data_dir) / "train_mask.bin", dtype=np.uint8, mode="r").reshape(-1, seq_len)
        self.n_val = int(min(512, max(8, num_blocks // 50)))
        self.n_train = num_blocks - self.n_val
        self.mb = micro_batch

    def next_batch(self, perm, cursor):
        n = len(perm)
        idxs = []
        for _ in range(self.mb):
            if cursor >= n:
                cursor = 0
            idxs.append(int(perm[cursor].item()))
            cursor += 1
        b_ids = torch.from_numpy(self.ids[idxs].astype(np.int64)).clone()
        b_mask = torch.from_numpy(self.mask[idxs].astype(np.int64)).clone()
        labels = torch.where(b_mask == 1, b_ids, torch.full_like(b_ids, -100))
        return b_ids, labels, cursor

    def fixed_val_batch(self, k: int):
        start = self.n_train
        end = len(self.ids)
        step = max(1, (end - start) // k)
        idxs = [start + (i * step) % max(1, end - start) for i in range(k)]
        b_ids = torch.from_numpy(self.ids[idxs].astype(np.int64)).clone()
        b_mask = torch.from_numpy(self.mask[idxs].astype(np.int64)).clone()
        labels = torch.where(b_mask == 1, b_ids, torch.full_like(b_ids, -100))
        return b_ids, labels


def download_ckpt_from_release(repo: str, tag: str, dest_path: str, retries: int = 6) -> bool:
    for attempt in range(1, retries + 1):
        cmd = [
            "gh", "release", "download", tag, "-R", repo,
            "-p", "m01_ckpt_latest.pt", "-D", os.path.dirname(dest_path) or ".", "--clobber",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if p.returncode == 0 and os.path.exists(dest_path) and os.path.getsize(dest_path) > 1000:
            # Rename to avoid clobbering local final path mid-save; move atomically
            target_dl = Path(os.path.dirname(dest_path) or ".") / "m01_ckpt_latest.pt"
            if str(target_dl.resolve()) != str(Path(dest_path).resolve()):
                os.replace(str(target_dl), dest_path)
            return True
        print(f"[resume] Attempt {attempt}/{retries} downloading checkpoint failed: {p.stderr[-200:]}", flush=True)
        time.sleep(10)
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="/tmp/m01data")
    p.add_argument("--out_dir", default="/tmp/m01out")
    p.add_argument("--train_minutes", type=float, default=270.0, help="Max training time for THIS leg (minutes)")
    p.add_argument("--schedule_total_min", type=float, default=270.0, help="Total planned training minutes across all legs for cosine LR")
    p.add_argument("--save_every_min", type=float, default=10.0, help="Periodic checkpoint + release upload interval in minutes")
    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--resume", default="auto", help="auto | never | path to checkpoint .pt")
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    p.add_argument("--release_tag", default="nla-m01-pilot")
    p.add_argument("--upload", type=int, default=1 if os.environ.get("GITHUB_ACTIONS") == "true" else 0)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    os.makedirs(args.out_dir, exist_ok=True)
    loader = BlockLoader(args.data_dir, seq_len=512, micro_batch=args.micro_batch)
    cfg = PilotConfig(vocab_size=int(loader.manifest.get("vocab_size", 16384)))

    model = M01PilotLM(cfg)
    decay_params = [p for p in model.parameters() if p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr, betas=(0.9, 0.95), fused=True,
    )

    step = 0
    tokens_seen = 0
    elapsed_train_sec = 0.0
    perm = torch.randperm(loader.n_train)
    cursor = 0
    ckpt_path = os.path.join(args.out_dir, "ckpt_latest.pt")

    resume_source = None
    local_in = os.path.join(args.out_dir, "resume_in.pt")
    if args.resume not in ("auto", "never"):
        if os.path.exists(args.resume):
            resume_source = args.resume
        else:
            raise FileNotFoundError(f"--resume checkpoint not found: {args.resume}")
    elif args.resume == "auto":
        for cand in (ckpt_path, os.path.join(args.out_dir, "stage", "m01_ckpt_latest.pt")):
            if os.path.exists(cand):
                resume_source = cand
                break
        if resume_source is None and args.upload and args.repo:
            if download_ckpt_from_release(args.repo, args.release_tag, local_in):
                resume_source = local_in
        if resume_source is None and os.path.exists(local_in):
            resume_source = local_in

    if resume_source:
        print(f"[resume] Loading checkpoint from {resume_source}", flush=True)
        ck = torch.load(resume_source, map_location="cpu", weights_only=False)
        if ck["model_config"]["vocab_size"] == cfg.vocab_size:
            model.load_state_dict(ck["model_state_dict"], strict=True)
            opt.load_state_dict(ck["optimizer_state_dict"])
            step = int(ck["step"])
            tokens_seen = int(ck["tokens_seen"])
            elapsed_train_sec = float(ck["elapsed_train_sec"])
            if "perm" in ck and ck["perm"] is not None and len(ck["perm"]) == loader.n_train:
                perm = ck["perm"].long()
            cursor = int(ck["cursor"]) % loader.n_train
            try:
                random.setstate(ck["py_rng"])
                np.random.set_state(ck["np_rng"])
                torch.set_rng_state(ck["torch_rng"])
            except Exception as e:
                print(f"[resume] RNG restore warning (non-fatal): {e}", flush=True)
            print(f"[resume] Resumed at step={step}, tokens={tokens_seen:,}, elapsed_train_min={elapsed_train_sec/60:.1f}", flush=True)
        else:
            print("[resume] Vocab size mismatch in checkpoint, starting fresh instead.", flush=True)
            resume_source = None

    uploader = BackgroundUploader(args.out_dir, args.repo, args.release_tag, enabled=bool(args.upload))
    stage_dir = Path(args.out_dir) / "stage"
    history_path = Path(args.out_dir) / "train_history.jsonl"
    loss_ema = None
    metrics_lock = threading.Lock()
    leg_start_wall = time.time()
    last_save_wall = leg_start_wall - 999999.0  # force immediate save at step 0 / step 1
    last_val_loss = None

    def write_live_metrics(extra=None):
        nonlocal last_val_loss
        with metrics_lock:
            payload = {
                "model_name": MODEL_DISPLAY_NAME,
                "step": step,
                "tokens_seen": tokens_seen,
                "elapsed_train_min": round(elapsed_train_sec / 60.0, 2),
                "leg_wall_min": round((time.time() - leg_start_wall) / 60.0, 2),
                "loss_ema": round(loss_ema, 4) if loss_ema is not None else None,
                "val_loss_last": round(last_val_loss, 4) if last_val_loss is not None else None,
                "lr": round(opt.param_groups[0]["lr"], 6),
                "save_every_min": args.save_every_min,
                "last_upload_ok": uploader.last_upload_ok,
                "last_upload_error": uploader.last_error[-200:],
                "updated_at_epoch": time.time(),
            }
            if extra:
                payload.update(extra)
            tmp = Path(args.out_dir) / "live_metrics.json.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(str(tmp), str(stage_dir / "live_metrics.json"))

    def save_all(reason: str):
        nonlocal last_save_wall
        t0 = time.time()
        # Move optimizer/model state to CPU already (CPU training). Save atomically.
        ckpt = {
            "model_config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "step": step,
            "tokens_seen": tokens_seen,
            "elapsed_train_sec": elapsed_train_sec,
            "perm": perm,
            "cursor": cursor,
            "py_rng": random.getstate(),
            "np_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "data_version": DATA_VERSION,
            "schedule_total_min": args.schedule_total_min,
            "run_id": os.environ.get("GITHUB_RUN_ID", "local"),
            "reason": reason,
            "saved_at_epoch": time.time(),
        }
        tmp_ck = Path(args.out_dir) / "ckpt_latest.pt.tmp"
        torch.save(ckpt, str(tmp_ck))
        os.replace(str(tmp_ck), str(stage_dir / "m01_ckpt_latest.pt"))

        tmp_m = Path(args.out_dir) / "model_weights.pt.tmp"
        torch.save({"model_config": cfg.to_dict(), "model_state_dict": model.state_dict()}, str(tmp_m))
        os.replace(str(tmp_m), str(stage_dir / "m01_model_latest.pt"))

        write_live_metrics({"save_reason": reason})
        last_save_wall = time.time()
        uploader.submit()
        print(
            f"[save] ({reason}) step={step} tokens={tokens_seen:,} train_min={elapsed_train_sec/60:.1f} "
            f"saved in {time.time()-t0:.1f}s",
            flush=True,
        )

    def quick_val():
        nonlocal last_val_loss
        model.eval()
        losses = []
        with torch.no_grad():
            for k in range(4):
                bx, by = loader.fixed_val_batch(8)
                out = model(bx, labels=by)
                losses.append(float(out["loss"].item()))
        model.train()
        last_val_loss = sum(losses) / len(losses)

    model.train()
    horizon_sec = max(60.0, args.schedule_total_min * 60.0)
    save_every_sec = max(1.0, args.save_every_min * 60.0)
    leg_budget_sec = max(1.0, args.train_minutes * 60.0)

    # Immediate initial checkpoint (protects relay against early crash)
    save_all("initial_or_leg_start")
    model.train()

    hist_file = open(history_path, "a", encoding="utf-8")

    try:
        while True:
            now = time.time()
            leg_elapsed = now - leg_start_wall
            if STOP_EVENT.is_set():
                print("[train] Stop requested; breaking loop.", flush=True)
                break
            if leg_elapsed >= leg_budget_sec:
                print(f"[train] Leg time budget reached ({leg_elapsed/60:.1f} min); breaking loop.", flush=True)
                break

            bx, by, cursor = loader.next_batch(perm, cursor)
            mult = lr_multiplier(elapsed_train_sec, horizon_sec, warmup_ratio=0.03, min_ratio=args.min_lr_ratio)
            for g in opt.param_groups:
                g["lr"] = args.lr * mult

            opt.zero_grad(set_to_none=True)
            out = model(bx, labels=by)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            dt = time.time() - now
            step += 1
            tokens_seen += bx.numel()
            elapsed_train_sec += dt
            lv = float(loss.item())
            loss_ema = lv if loss_ema is None else (0.98 * loss_ema + 0.02 * lv)
            avg_tok_s = (args.micro_batch * loader.seq_len) / max(1e-3, dt)

            if step == 1 or step % 20 == 0:
                print(
                    f"step {step} | loss {lv:.4f} (ema {loss_ema:.4f}) | lr {opt.param_groups[0]['lr']:.5f} | "
                    f"{avg_tok_s:.0f} tok/s | tokens {tokens_seen:,} | elapsed_train {elapsed_train_sec/60:.1f}m",
                    flush=True,
                )
            if step % 20 == 0:
                rec = {
                    "step": step, "loss": round(lv, 5), "loss_ema": round(loss_ema, 5),
                    "lr": opt.param_groups[0]["lr"], "tok_s": round(avg_tok_s, 1),
                    "tokens_seen": tokens_seen, "elapsed_train_sec": round(elapsed_train_sec, 1),
                    "ts": time.time(),
                }
                hist_file.write(json.dumps(rec) + "\n")
                hist_file.flush()
                # Keep small staged history in sync for release uploads
                shutil.copyfile(str(history_path), str(stage_dir / "train_history.jsonl"))

            if time.time() - last_save_wall >= save_every_sec:
                quick_val()
                save_all("periodic_10min")
                model.train()

    except Exception as e:
        import traceback
        print(f"[train] Training exception: {e}\n{traceback.format_exc()}", flush=True)
        try:
            save_all("exception_emergency")
            uploader.close_and_flush(timeout=180)
        finally:
            hist_file.close()
        raise

    # Normal / signal completion: quick val and final synchronous flush
    quick_val()
    save_all("leg_end_final")
    uploader.close_and_flush(timeout=240)
    write_live_metrics({"save_reason": "leg_end_uploaded"})
    # Upload once more synchronously to ensure final status JSON on release reflects final save
    if uploader.enabled:
        subprocess.run(
            ["gh", "release", "upload", args.release_tag, "-R", args.repo,
             str(stage_dir / "live_metrics.json"), str(stage_dir / "train_history.jsonl"), "--clobber"],
            capture_output=True, text=True, timeout=120,
        )
    hist_file.close()
    print(f"[train] Leg finished cleanly at step={step}, tokens={tokens_seen:,}, train_min={elapsed_train_sec/60:.1f}.", flush=True)


if __name__ == "__main__":
    main()
