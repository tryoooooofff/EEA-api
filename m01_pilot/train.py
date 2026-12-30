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
    """Queue-based background uploader using IMMUTABLE versioned asset names.

    Why versioned names: `gh release upload --clobber` deletes the old asset BEFORE uploading the new
    one (a multi-minute gap for 245MB ckpts). Versioned assets are brand-new names, so old good checkpoints
    remain downloadable during upload. We only overwrite tiny JSON pointer/status files AFTER the
    new checkpoint finishes uploading, and prune old checkpoints keeping the newest 2.
    """

    def __init__(self, out_dir: str, repo: str, tag: str, enabled: bool):
        import queue
        self.out_dir = Path(out_dir)
        self.stage_dir = self.out_dir / "stage"
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.repo = repo
        self.tag = tag
        self.enabled = enabled and bool(repo and tag)
        self.q = queue.Queue()
        self.last_upload_ok = None
        self.last_upload_ts = 0.0
        self.last_error = ""
        self._uploaded_local = set()
        if self.enabled:
            ensure_release(repo, tag)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, bundle: dict):
        self.q.put(bundle)

    def _upload_big_files(self, bundle: dict) -> bool:
        for attempt in range(1, 4):
            try:
                cmd = [
                    "gh", "release", "upload", self.tag, "-R", self.repo,
                    bundle["ckpt_path"], bundle["model_path"], "--clobber",
                ]
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
                if p.returncode == 0:
                    return True
                msg = (p.stderr or p.stdout)[-300:]
            except Exception as e:
                msg = str(e)
            print(f"[sync] Big-file upload attempt {attempt}/3 failed: {msg}", flush=True)
            time.sleep(20)
        self.last_error = f"big-file upload failed after 3 attempts"
        return False

    def _process(self, bundle: dict):
        if not self.enabled:
            self.last_upload_ok = True
            self.last_upload_ts = time.time()
            return
        ok = self._upload_big_files(bundle)
        if not ok:
            self.last_upload_ok = False
            return
        self._uploaded_local.add(Path(bundle["ckpt_path"]).name)
        self._uploaded_local.add(Path(bundle["model_path"]).name)

        # Big checkpoint is now 100% on Release; atomically point followers to it
        upl_dir = self.out_dir / f"upl_{bundle['ts']}"
        upl_dir.mkdir(parents=True, exist_ok=True)
        pointer = {
            "model_name": MODEL_DISPLAY_NAME,
            "step": bundle["step"],
            "tokens_seen": bundle["tokens_seen"],
            "ckpt_asset": bundle["ckpt_asset"],
            "model_asset": bundle["model_asset"],
            "saved_at_epoch": time.time(),
        }
        with open(upl_dir / "m01_latest_pointer.json", "w", encoding="utf-8") as f:
            json.dump(pointer, f, ensure_ascii=False, indent=2)
        live = dict(bundle["live_metrics"])
        live.update({"last_upload_ok": True, "ckpt_asset": bundle["ckpt_asset"]})
        with open(upl_dir / "live_metrics.json", "w", encoding="utf-8") as f:
            json.dump(live, f, ensure_ascii=False, indent=2)

        small_files = [str(upl_dir / "m01_latest_pointer.json"), str(upl_dir / "live_metrics.json")]
        hist_src = self.out_dir / "train_history.jsonl"
        if hist_src.exists():
            shutil.copyfile(str(hist_src), str(upl_dir / "train_history.jsonl"))
            small_files.append(str(upl_dir / "train_history.jsonl"))

        try:
            p = subprocess.run(
                ["gh", "release", "upload", self.tag, "-R", self.repo, "--clobber"] + small_files,
                capture_output=True, text=True, timeout=120,
            )
            if p.returncode != 0:
                print(f"[sync] Pointer upload warning: {(p.stderr or p.stdout)[-200:]}", flush=True)
        except Exception as e:
            print(f"[sync] Pointer upload exception: {e}", flush=True)

        self.last_upload_ok = True
        self.last_upload_ts = time.time()
        self.last_error = ""
        self._prune_old_assets()
        print(f"[sync] Uploaded versioned checkpoint {bundle['ckpt_asset']} + pointer at {time.strftime('%H:%M:%S')}", flush=True)

    def _prune_old_assets(self, keep: int = 2):
        try:
            p = subprocess.run(
                ["gh", "api", f"repos/{self.repo}/releases/tags/{self.tag}"],
                capture_output=True, text=True, timeout=60,
            )
            if p.returncode != 0:
                return
            assets = json.loads(p.stdout).get("assets", [])
            for prefix in ("m01_ckpt_step", "m01_model_step"):
                group = sorted(
                    [a for a in assets if a["name"].startswith(prefix) and a["name"].endswith(".pt")],
                    key=lambda a: a["id"],
                )
                for a in group[:-keep]:
                    subprocess.run(
                        ["gh", "api", "-X", "DELETE", f"repos/{self.repo}/releases/assets/{a['id']}"],
                        capture_output=True, text=True, timeout=30,
                    )
            # Clean local stage files ONLY if their upload already succeeded and they are not among newest `keep`
            for pattern in ("m01_ckpt_step*.pt", "m01_model_step*.pt"):
                local_all = sorted(self.stage_dir.glob(pattern), key=lambda f: f.stat().st_mtime)
                protected = {f.name for f in local_all[-keep:]}
                for f in local_all:
                    if f.name not in protected and f.name in self._uploaded_local:
                        try:
                            f.unlink()
                        except Exception:
                            pass
        except Exception as e:
            print(f"[sync] Prune warning (non-fatal): {e}", flush=True)

    def _run(self):
        while True:
            bundle = self.q.get()
            if bundle is None:
                self.q.task_done()
                break
            try:
                self._process(bundle)
            except Exception as e:
                self.last_error = str(e)
                print(f"[sync] Process error: {e}", flush=True)
            finally:
                self.q.task_done()

    def close_and_flush(self, timeout: float = 1200.0):
        self.q.put(None)
        self.thread.join(timeout=timeout)


def lr_multiplier(elapsed_sec: float, total_horizon_sec: float, warmup_ratio: float = 0.03, min_ratio: float = 0.1) -> float:
    p = max(0.0, min(1.0, elapsed_sec / max(1.0, total_horizon_sec)))
    if p < warmup_ratio:
        return max(0.05, p / warmup_ratio)
    t = (p - warmup_ratio) / max(1e-9, 1.0 - warmup_ratio)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))
    return min_ratio + (1.0 - min_ratio) * cosine


ALLOWED_DATA_VERSIONS = (DATA_VERSION, "m01-cot-v1", "m01-cot-interleave-v1", "m01-cot-ah-v1", "m01-cot-ah2-v1", "m01-cot-ah3-v1")


class BlockLoader:
    def __init__(self, data_dir: str, seq_len: int, micro_batch: int):
        with open(Path(data_dir) / "data_manifest.json", "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        if self.manifest.get("data_version") not in ALLOWED_DATA_VERSIONS:
            raise RuntimeError(f"Data version mismatch: {self.manifest.get('data_version')} not in {ALLOWED_DATA_VERSIONS}")
        manifest_seq_len = int(self.manifest.get("seq_len") or 512)
        if seq_len in (None, 0):
            seq_len = manifest_seq_len
        seq_len = int(seq_len)
        if seq_len != manifest_seq_len:
            raise RuntimeError(
                f"seq_len={seq_len} does not match data_manifest.json seq_len={manifest_seq_len}; "
                "regenerate or reselect the matching dataset"
            )
        num_blocks = int(self.manifest["num_blocks"])
        ids_path = Path(data_dir) / "train_ids.bin"
        mask_path = Path(data_dir) / "train_mask.bin"
        expected_ids_bytes = num_blocks * seq_len * 2
        expected_mask_bytes = num_blocks * seq_len
        if ids_path.stat().st_size != expected_ids_bytes or mask_path.stat().st_size != expected_mask_bytes:
            raise RuntimeError(
                f"Block file size mismatch at seq_len={seq_len}: "
                f"ids={ids_path.stat().st_size} (expect {expected_ids_bytes}), "
                f"mask={mask_path.stat().st_size} (expect {expected_mask_bytes}), num_blocks={num_blocks}"
            )
        self.seq_len = seq_len
        self.ids = np.memmap(ids_path, dtype=np.uint16, mode="r").reshape(num_blocks, seq_len)
        self.mask = np.memmap(mask_path, dtype=np.uint8, mode="r").reshape(num_blocks, seq_len)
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
    work_dir = os.path.dirname(dest_path) or "."
    os.makedirs(work_dir, exist_ok=True)
    for attempt in range(1, retries + 1):
        asset_name = None
        # Preferred: atomic pointer to an immutable, fully uploaded versioned checkpoint
        pp = subprocess.run(
            ["gh", "release", "download", tag, "-R", repo, "-p", "m01_latest_pointer.json", "-D", work_dir, "--clobber"],
            capture_output=True, text=True, timeout=60,
        )
        ptr_path = Path(work_dir) / "m01_latest_pointer.json"
        if pp.returncode == 0 and ptr_path.exists():
            try:
                ptr = json.load(open(ptr_path, "r", encoding="utf-8"))
                asset_name = ptr.get("ckpt_asset")
            except Exception:
                asset_name = None
        if not asset_name:
            asset_name = "m01_ckpt_latest.pt"

        dl_dir = os.path.join(work_dir, f"dl_ckpt_{attempt}")
        os.makedirs(dl_dir, exist_ok=True)
        p = subprocess.run(
            ["gh", "release", "download", tag, "-R", repo, "-p", asset_name, "-D", dl_dir, "--clobber"],
            capture_output=True, text=True, timeout=600,
        )
        dl_file = Path(dl_dir) / asset_name
        if p.returncode == 0 and dl_file.exists() and dl_file.stat().st_size > 1_000_000:
            os.replace(str(dl_file), dest_path)
            print(f"[resume] Downloaded checkpoint asset {asset_name} -> {dest_path}", flush=True)
            return True
        print(f"[resume] Attempt {attempt}/{retries} downloading {asset_name} failed: {p.stderr[-200:]}", flush=True)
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
    p.add_argument("--seq_len", type=int, default=0,
                   help="Training sequence length (0 = auto-detect from data_manifest.json; must match packed blocks)")
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--resume", default="auto", help="auto | never | path to checkpoint .pt")
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    p.add_argument("--release_tag", default="nla-m01-pilot-v2")
    p.add_argument("--upload", type=int, default=1 if os.environ.get("GITHUB_ACTIONS") == "true" else 0)
    p.add_argument("--sft_reset", type=int, default=0,
                   help="1 = SFT mode: load only model weights from checkpoint, reset optimizer/step/LR clock for a fresh cosine schedule")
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
    loader = BlockLoader(args.data_dir, seq_len=args.seq_len, micro_batch=args.micro_batch)
    cfg = PilotConfig(
        vocab_size=int(loader.manifest.get("vocab_size", 16384)),
        max_seq_len=max(512, int(loader.seq_len)),
    )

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
        local_stage_ckpts = sorted(Path(args.out_dir, "stage").glob("m01_ckpt_step*.pt"), key=lambda f: f.stat().st_mtime)
        local_cands = [ckpt_path] + ([str(local_stage_ckpts[-1])] if local_stage_ckpts else [])
        for cand in local_cands:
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
            if args.sft_reset:
                # SFT: keep weights only; fresh optimizer, step counter and LR schedule clock
                step = 0
                tokens_seen = 0
                elapsed_train_sec = 0.0
                print(f"[resume] SFT mode: loaded weights from step={int(ck.get('step', 0))}, reset optimizer/step/LR clock", flush=True)
            else:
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
            os.replace(str(tmp), str(Path(args.out_dir) / "live_metrics.json"))
            return payload

    def save_all(reason: str):
        nonlocal last_save_wall
        t0 = time.time()
        ts = int(time.time() * 1000)
        ckpt_name = f"m01_ckpt_step{step:07d}_{ts}.pt"
        model_name = f"m01_model_step{step:07d}_{ts}.pt"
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
        tmp_ck = Path(args.out_dir) / f"ckpt_{ts}.pt.tmp"
        torch.save(ckpt, str(tmp_ck))
        os.replace(str(tmp_ck), str(stage_dir / ckpt_name))

        tmp_m = Path(args.out_dir) / f"model_{ts}.pt.tmp"
        torch.save({"model_config": cfg.to_dict(), "model_state_dict": model.state_dict()}, str(tmp_m))
        os.replace(str(tmp_m), str(stage_dir / model_name))

        live_payload = write_live_metrics({"save_reason": reason})
        last_save_wall = time.time()
        uploader.submit({
            "ckpt_path": str(stage_dir / ckpt_name),
            "model_path": str(stage_dir / model_name),
            "ckpt_asset": ckpt_name,
            "model_asset": model_name,
            "step": step,
            "tokens_seen": tokens_seen,
            "live_metrics": live_payload,
            "ts": ts,
        })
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
            uploader.close_and_flush(timeout=900)
        finally:
            hist_file.close()
        raise

    # Normal / signal completion: quick val and final synchronous flush
    quick_val()
    save_all("leg_end_final")
    uploader.close_and_flush(timeout=1200)
    write_live_metrics({"save_reason": "leg_end_uploaded"})
    # Upload once more synchronously to ensure final status JSON on release reflects final save
    if uploader.enabled:
        subprocess.run(
            ["gh", "release", "upload", args.release_tag, "-R", args.repo,
             str(Path(args.out_dir) / "live_metrics.json"), str(history_path), "--clobber"],
            capture_output=True, text=True, timeout=120,
        )
    hist_file.close()
    print(f"[train] Leg finished cleanly at step={step}, tokens={tokens_seen:,}, train_min={elapsed_train_sec/60:.1f}.", flush=True)


if __name__ == "__main__":
    main()
