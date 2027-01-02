"""L-series step-1 pretraining on Kaggle (2xT4) or any CUDA/CPU box.

Mirrors the checkpointing discipline of ``m01_pilot/train.py``, adapted to
multi-GPU pretraining:

- Atomic checkpoint (``checkpoint_last.pt``) on a wall-clock cadence
  (--save-every-minutes, default 15) AND/OR every N optimizer steps
  (--save-every-steps, default 500), plus an initial save at leg start and a
  final save at leg end.  Writes go to a ``.tmp`` file then ``os.replace``,
  so a kill mid-write never corrupts the previous good checkpoint.
- Exact resume: model + AdamW state + GradScaler + LR clock (derived from
  the step) + RNG states are stored in the checkpoint.  The data loader is
  stateless (see data.py), so the step alone is the data cursor.
- SIGINT/SIGTERM set a flag: training stops after the current step and a
  final checkpoint is written.
- Logs to stdout at least every --log-every-sec seconds (default 60) and
  every --log-every-steps steps; every log line is also appended as JSON to
  ``train_log.jsonl`` in the output dir (rank 0 only).

Launch on Kaggle (2xT4):
    !torchrun --standalone --nproc_per_node=2 l_series/train.py \
        --zh-dir /kaggle/working/l-zh-wiki --zh-dir /kaggle/working/l-zh-opencsg-1 \
        --en-dir /kaggle/input/<fineweb-edu-shards-dataset> \
        --code-dir /kaggle/working/l-code-stackedu \
        --out-dir /kaggle/working/l02b-v1-run \
        --lr 3e-4 --max-minutes 660

A Kaggle GPU session is <12h, so a 30h run is several "legs": end each leg
with a checkpoint in the notebook output (Save Version), attach that output
as a dataset in the next session, and pass
``--resume /kaggle/input/<your-output-dataset>/checkpoint_last.pt``.
Each leg stops itself before the session limit via --max-minutes and writes
a final checkpoint.
"""

import argparse
import contextlib
import json
import math
import os
import random
import re
import shutil
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from data import MixtureLoader, streams_from_dirs
from model import LConfig, LSeriesLM, parameter_breakdown

STOP_REQUESTED = False


def _sig_handler(signum, frame):
    global STOP_REQUESTED
    print(f"[train] signal {signum} received; will stop after current step and save", flush=True)
    STOP_REQUESTED = True


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _fmt_hms(seconds):
    seconds = int(seconds)
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def build_parser():
    p = argparse.ArgumentParser(description="L-series step-1 pretraining")
    # data
    p.add_argument("--zh-dir", action="append", required=True, help="dir(s) with zh .bin shards (repeatable)")
    p.add_argument("--en-dir", action="append", required=True, help="dir(s) with en .bin/.npy shards (repeatable)")
    p.add_argument("--code-dir", action="append", required=True, help="dir(s) with code .bin shards (repeatable)")
    p.add_argument("--zh-weight", type=float, default=0.55)
    p.add_argument("--en-weight", type=float, default=0.35)
    p.add_argument("--code-weight", type=float, default=0.10)
    p.add_argument("--pattern-period", type=int, default=20)
    p.add_argument("--include-val-shards", action="store_true", help="also use *val*.bin shards (default: exclude)")
    # model (defaults = L0.2B preset; override for smoke tests)
    p.add_argument("--vocab-size", type=int, default=50257)
    p.add_argument("--d-model", type=int, default=768)
    p.add_argument("--n-layers", type=int, default=26)
    p.add_argument("--n-heads", type=int, default=12)
    p.add_argument("--n-kv-heads", type=int, default=4)
    p.add_argument("--ff-dim", type=int, default=2048)
    p.add_argument("--sliding-window", type=int, default=512)
    p.add_argument("--global-every", type=int, default=4)
    p.add_argument("--rope-theta", type=float, default=10000.0)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--no-grad-checkpointing", action="store_true", help="disable gradient checkpointing (faster, more VRAM)")
    # training
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--micro-batch", type=int, default=4, help="sequences per GPU per micro-step")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--schedule", choices=["wsd", "cosine"], default="wsd",
                   help="wsd = warmup then stable (optional late decay); cosine = decay over --total-steps")
    p.add_argument("--total-steps", type=int, default=0, help="0 = derive from --max-steps/--target-tokens, else unbounded")
    p.add_argument("--decay-steps", type=int, default=0, help="wsd only: cosine decay over the last N steps of --total-steps")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=0, help="absolute step limit (0 = none)")
    p.add_argument("--target-tokens", type=int, default=0, help="absolute cumulative token limit (0 = none)")
    p.add_argument("--max-minutes", type=float, default=0.0, help="wall-clock limit for THIS leg/session (0 = none)")
    p.add_argument("--ce-chunk-tokens", type=int, default=2048)
    # checkpointing / logging / resume
    p.add_argument("--out-dir", default=None)
    p.add_argument("--resume", default="auto", help="'auto' | 'never' | path to checkpoint .pt")
    p.add_argument("--save-every-steps", type=int, default=500)
    p.add_argument("--save-every-minutes", type=float, default=15.0)
    p.add_argument("--milestone-every-steps", type=int, default=0, help="0 = no milestone copies")
    p.add_argument("--keep-milestones", type=int, default=2)
    p.add_argument("--save-at-start", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-optimizer", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--log-every-steps", type=int, default=20)
    p.add_argument("--log-every-sec", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--amp-dtype", choices=["auto", "fp16", "bf16", "none"], default="auto")
    p.add_argument("--sdpa-backend", choices=["auto", "flash", "efficient", "math"], default="auto",
                   help="force an SDPA backend (benchmarking on T4: flash is unavailable there)")
    return p


def lr_at_step(step_zero_based, args, total_steps):
    """LR for the update starting at ``step_zero_based`` (0-based)."""
    s = step_zero_based + 1  # 1-based progress count
    warm = max(1, args.warmup_steps)
    if s <= warm:
        return args.lr * (s / warm)
    min_ratio = (args.min_lr / args.lr) if args.lr > 0 else 0.1
    if total_steps and total_steps > warm:
        if args.schedule == "cosine":
            p = min(1.0, max(0.0, (s - warm) / max(1, total_steps - warm)))
            return args.lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))
        if args.schedule == "wsd" and args.decay_steps > 0:
            decay_start = total_steps - args.decay_steps
            if s > decay_start:
                p = min(1.0, (s - decay_start) / max(1, args.decay_steps))
                return args.lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))
    return args.lr


def _no_autocast():
    try:
        return torch.amp.autocast("cuda", enabled=False)
    except Exception:
        return contextlib.nullcontext()


class _ChunkedLMHeadCE(torch.autograd.Function):
    """Tied-embedding LM head + chunked cross-entropy with a manual backward.

    Why: the naive chunked version keeps every chunk's FP32 logits
    (chunk_tokens x 50257 x 4 B) alive until backward (~1.65 GB for 8192
    tokens), and the 50257-wide GEMM is not 8/64-aligned so cuBLAS drops off
    the T4 HMMA Tensor Core path.  Here the vocab weight is zero-padded to a
    multiple of 64 for the GEMM only (logits sliced back to V before the
    softmax), each chunk's dlogits = probs - one_hot is formed in place and
    both d_hidden and d_weight are accumulated immediately -- only the two
    gradient buffers survive between forward and backward.  Numerically equal
    to F.cross_entropy on the fp32 logits (targets are plain ids, no -100).
    """

    @staticmethod
    def forward(ctx, hidden, emb_weight, targets, chunk_tokens):
        orig_shape = hidden.shape
        d = orig_shape[-1]
        v = emb_weight.shape[0]
        h = hidden.reshape(-1, d)
        t = targets.reshape(-1)
        n = t.numel()
        pad_v = (64 - (v % 64)) % 64
        compute_dtype = h.dtype
        grad_scale = 4.0 if compute_dtype == torch.float16 else 1.0
        with torch.no_grad(), _no_autocast():
            w = emb_weight.to(compute_dtype)
            w_pad = F.pad(w, (0, 0, 0, pad_v)) if pad_v else w
            d_h = torch.empty_like(h)
            d_w = torch.zeros(emb_weight.shape, dtype=torch.float32, device=emb_weight.device)
            loss_sum = torch.zeros((), device=h.device, dtype=torch.float32)
            rows = torch.arange(chunk_tokens, device=h.device)
            for s in range(0, n, chunk_tokens):
                e = min(s + chunk_tokens, n)
                c = e - s
                h_c = h[s:e]
                t_c = t[s:e]
                logits = F.linear(h_c, w_pad)[:, :v].float()
                log_probs = F.log_softmax(logits, dim=-1)
                loss_sum += F.nll_loss(log_probs, t_c, reduction="sum")
                probs = log_probs.exp_()          # in place: dlogits = probs - one_hot
                probs[rows[:c], t_c] -= 1.0
                if grad_scale != 1.0:
                    probs.mul_(grad_scale)
                if pad_v:
                    d_logits = torch.zeros((c, v + pad_v), device=h.device, dtype=compute_dtype)
                    d_logits[:, :v] = probs.to(compute_dtype)
                else:
                    d_logits = probs.to(compute_dtype)
                d_h[s:e] = torch.matmul(d_logits, w_pad)
                d_w.add_(torch.matmul(d_logits.t(), h_c)[:v].float())
        ctx.save_for_backward(d_h.view(orig_shape), d_w)
        ctx.inv_scale = 1.0 / (n * grad_scale)
        ctx.w_dtype = emb_weight.dtype
        return loss_sum / n

    @staticmethod
    def backward(ctx, grad_output):
        d_h, d_w = ctx.saved_tensors
        factor = grad_output.to(torch.float32) * ctx.inv_scale
        return d_h.mul(factor.to(d_h.dtype)), d_w.mul(factor).to(ctx.w_dtype), None, None


def chunked_cross_entropy(hidden, emb_weight, targets, chunk_tokens):
    return _ChunkedLMHeadCE.apply(hidden, emb_weight, targets, int(chunk_tokens))


def _fetch_micro_u16(loader, step, micro_idx, rank, world_size, micro_batch, grad_accum):
    """Load one micro-batch of sequences as a CPU uint16 tensor [micro, seq+1]
    (zero Python int boxing; run on a worker thread to overlap with the GPU)."""
    _srcs, rows = loader.get_batch(step, micro_idx, rank, world_size, micro_batch, grad_accum)
    buf = bytearray()
    for r in rows:
        buf.extend(r.tobytes() if hasattr(r, "tobytes") else r)
    return torch.frombuffer(buf, dtype=torch.uint16).view(len(rows), -1)


def sdpa_backend_context(name):
    """Context manager forcing one SDPA backend (auto = PyTorch dispatch)."""
    if name == "auto":
        return contextlib.nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        mapping = {"flash": SDPBackend.FLASH_ATTENTION,
                   "efficient": SDPBackend.EFFICIENT_ATTENTION,
                   "math": SDPBackend.MATH}
        return sdpa_kernel(mapping[name])
    except Exception:
        pass
    try:
        from torch.backends.cuda import sdp_kernel
        return sdp_kernel(enable_flash=(name == "flash"),
                          enable_mem_efficient=(name == "efficient"),
                          enable_math=(name == "math"))
    except Exception as e:
        print(f"[warn] --sdpa-backend {name} unavailable ({e!r}); falling back to auto dispatch", flush=True)
        return contextlib.nullcontext()


def bf16_hw_supported():
    """True only when bf16 has real hardware support (Ampere+).  Newer
    PyTorch defaults torch.cuda.is_bf16_supported() to including_emulation=True,
    which reports True on T4 -- and emulated bf16 there is ~10x slower than
    fp16 tensor cores."""
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def main():
    args = build_parser().parse_args()

    # ---------- distributed ----------
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    is_main = rank == 0

    if args.device == "cpu" or not torch.cuda.is_available():
        device = torch.device("cpu")
        local_device = "cpu"
    else:
        if not distributed:
            local_rank = 0
        device = torch.device(f"cuda:{local_rank}")
        local_device = "cuda"
        torch.cuda.set_device(local_rank)
    use_cuda = device.type == "cuda"

    def log_print(msg):
        if is_main:
            print(msg, flush=True)

    # ---------- config / model ----------
    cfg = LConfig(
        vocab_size=args.vocab_size, d_model=args.d_model, n_layers=args.n_layers,
        n_heads=args.n_heads, n_kv_heads=args.n_kv_heads, ff_dim=args.ff_dim,
        max_seq_len=args.max_seq_len, sliding_window=args.sliding_window,
        global_every=args.global_every, rope_theta=args.rope_theta,
    )
    bd = parameter_breakdown(cfg)
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    model = LSeriesLM(cfg)
    model.set_gradient_checkpointing(not args.no_grad_checkpointing)
    model.to(device)
    log_print(f"[model] LSeriesLM cfg={cfg.to_dict()}")
    log_print(f"[model] params total={bd['total']:,} ({bd['total_params_M']:.1f}M) "
              f"embedding/tied={bd['embedding_tied']:,} blocks={bd['blocks']:,} "
              f"layers: global={bd['n_global_layers']} sliding={bd['n_sliding_layers']}")

    # ---------- data ----------
    streams = streams_from_dirs(
        {"zh": args.zh_dir, "en": args.en_dir, "code": args.code_dir},
        include_val=args.include_val_shards)
    weights = {"zh": args.zh_weight, "en": args.en_weight, "code": args.code_weight}
    loader = MixtureLoader(streams, weights, seq_len=args.seq_len, pattern_period=args.pattern_period)
    for s in streams.values():
        ssum = s.summary()
        log_print(f"[data] {ssum['name']}: files={ssum['files']} tokens={ssum['total_tokens']:,} "
                  f"({ssum['total_tokens'] / 1e9:.2f}B)")
    log_print(f"[data] mix weights={weights} pattern(period={len(loader.pattern)})={loader.pattern}")

    tokens_per_step = args.seq_len * args.micro_batch * args.grad_accum * world_size
    if args.total_steps > 0:
        total_steps = args.total_steps
    elif args.max_steps > 0:
        total_steps = args.max_steps
    elif args.target_tokens > 0:
        total_steps = math.ceil(args.target_tokens / tokens_per_step)
    else:
        total_steps = 0
    log_print(f"[train] tokens/step={tokens_per_step:,} micro_batch={args.micro_batch} "
              f"grad_accum={args.grad_accum} world={world_size} seq_len={args.seq_len} "
              f"total_steps={total_steps or 'unbounded'} schedule={args.schedule}")

    # ---------- optimizer / scaler ----------
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if p.ndim >= 2 and "emb" not in name:
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.weight_decay},
         {"params": no_decay_params, "weight_decay": 0.0}],
        lr=args.lr, betas=(args.beta1, args.beta2), eps=1e-8,
        fused=use_cuda)

    if args.amp_dtype == "none" or not use_cuda:
        amp_dtype = None
    elif args.amp_dtype == "bf16":
        amp_dtype = torch.bfloat16
    elif args.amp_dtype == "fp16":
        amp_dtype = torch.float16
    elif bf16_hw_supported():
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16  # T4: no bf16 tensor path, use fp16 + scaler
    scaler = torch.cuda.amp.GradScaler(enabled=(use_cuda and amp_dtype == torch.float16))
    if hasattr(model, "set_cast_dtype"):
        model.set_cast_dtype(amp_dtype)  # keep the residual stream + LM head CE in fp16/bf16
    log_print(f"[train] device={device} amp_dtype={amp_dtype} grad_scaler={scaler.is_enabled()} "
              f"grad_checkpointing={not args.no_grad_checkpointing} sdpa_backend={args.sdpa_backend}")

    # ---------- resume ----------
    out_dir = Path(args.out_dir) if args.out_dir else (
        Path("/kaggle/working/l02b-v1") if Path("/kaggle/working").exists() else Path("runs/l02b-v1"))
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        free_gb = shutil.disk_usage(out_dir).free / 1e9
        log_print(f"[train] out_dir={out_dir} disk_free={free_gb:.1f} GB")
        if free_gb < 8.0:
            log_print(f"[train] WARNING: only {free_gb:.1f} GB free in out_dir. A full checkpoint is "
                      f"~2.4 GB and atomic save peaks at ~2x that (tmp + previous). Free space "
                      f"before training (Kaggle /kaggle/working is capped at 20 GB) or saving will fail.")
    except Exception as e:
        log_print(f"[train] disk_usage check skipped: {e!r}")
    last_ckpt = out_dir / "checkpoint_last.pt"

    step = 0
    tokens_seen = 0
    elapsed_train_sec = 0.0
    resume_path = None
    if args.resume == "auto":
        resume_path = last_ckpt if last_ckpt.exists() else None
    elif args.resume != "never":
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"--resume checkpoint not found: {resume_path}")
    pending_rng = None
    if resume_path is not None:
        log_print(f"[resume] loading {resume_path}")
        try:
            ck = torch.load(resume_path, map_location=device, weights_only=False)
        except TypeError:
            ck = torch.load(resume_path, map_location=device)
        if ck.get("model_config") not in (None, cfg.to_dict()):
            log_print(f"[resume] WARNING model_config differs:\n  ckpt={ck.get('model_config')}\n  now ={cfg.to_dict()}")
        sig_now = loader.signature()
        for k in ("seq_len", "pattern"):
            if ck.get("loader_signature", {}).get(k) != sig_now.get(k):
                log_print(f"[resume] WARNING loader_signature[{k}] differs: "
                          f"ckpt={ck.get('loader_signature', {}).get(k)} now={sig_now.get(k)} "
                          f"(data windows will shift; tokens may repeat/skip at the boundary)")
        ck_totals = ck.get("loader_signature", {}).get("stream_totals")
        if ck_totals != sig_now.get("stream_totals"):
            log_print(f"[resume] WARNING stream token totals changed: ckpt={ck_totals} "
                      f"now={sig_now.get('stream_totals')}. This is only safe if new chunk dirs were "
                      f"APPENDED at the end of the --*-dir argument list (existing order unchanged) "
                      f"and no stream has wrapped an epoch yet; NEVER insert/remove/reorder shard "
                      f"dirs mid-run -- the step-derived cursor would shift.")
        if (args.micro_batch, args.grad_accum, world_size) != tuple(
                ck.get("train_geometry", (args.micro_batch, args.grad_accum, world_size))):
            log_print(f"[resume] WARNING batch geometry changed: ckpt={ck.get('train_geometry')} "
                      f"now=({args.micro_batch}, {args.grad_accum}, {world_size})")
        model.load_state_dict(ck["model"])
        if args.save_optimizer and ck.get("optimizer") is not None:
            optimizer.load_state_dict(ck["optimizer"])
        elif ck.get("optimizer") is None:
            log_print("[resume] WARNING checkpoint has no optimizer state (fresh AdamW)")
        if ck.get("scaler") is not None:
            try:
                scaler.load_state_dict(ck["scaler"])
            except Exception as e:
                log_print(f"[resume] scaler load skipped: {e}")
        step = int(ck.get("step", 0))
        tokens_seen = int(ck.get("tokens_seen", step * tokens_per_step))
        elapsed_train_sec = float(ck.get("elapsed_train_sec", 0.0))
        pending_rng = ck.get("rng")
        log_print(f"[resume] step={step} tokens_seen={tokens_seen:,} elapsed_train={elapsed_train_sec / 60:.1f}min")
        del ck

    # wrap DDP after weights are in place
    train_model = model
    if distributed:
        train_model = DDP(model, device_ids=[local_rank] if use_cuda else None,
                          output_device=local_rank if use_cuda else None,
                          gradient_as_bucket_view=True)  # grad views into buckets: saves ~0.8 GB + a full copy

    if pending_rng is not None:
        try:
            if pending_rng.get("python") is not None:
                random.setstate(pending_rng["python"])
            if pending_rng.get("torch") is not None:
                torch.set_rng_state(pending_rng["torch"].cpu())
            if use_cuda and pending_rng.get("cuda"):
                torch.cuda.set_rng_state_all(pending_rng["cuda"])
        except Exception as e:
            log_print(f"[resume] RNG restore skipped: {e}")

    if (not distributed) and use_cuda and torch.cuda.device_count() > 1:
        log_print(f"[warn] {torch.cuda.device_count()} GPUs visible but WORLD_SIZE=1: "
                  f"only 1 GPU used. Launch with: torchrun --nproc_per_node=2 {sys.argv[0]} ...")

    # ---------- checkpointing ----------
    def save_checkpoint(reason):
        nonlocal last_save_wall
        if is_main:
            payload = {
                "format_version": 1,
                "kind": "l_series_pretrain",
                "step": step,
                "tokens_seen": tokens_seen,
                "elapsed_train_sec": elapsed_train_sec,
                "model_config": cfg.to_dict(),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict() if args.save_optimizer else None,
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                "rng": {
                    "python": random.getstate(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if use_cuda else [],
                },
                "loader_signature": loader.signature(),
                "train_geometry": (args.micro_batch, args.grad_accum, world_size),
                "train_args": {
                    "lr": args.lr, "min_lr": args.min_lr, "weight_decay": args.weight_decay,
                    "warmup_steps": args.warmup_steps, "schedule": args.schedule,
                    "total_steps": total_steps, "decay_steps": args.decay_steps,
                    "seq_len": args.seq_len,
                },
                "saved_at": _now_iso(),
                "save_reason": reason,
            }
            tmp = out_dir / "checkpoint_last.pt.tmp"
            t0 = time.time()
            torch.save(payload, str(tmp))
            os.replace(tmp, last_ckpt)
            info = {k: payload[k] for k in ("step", "tokens_seen", "elapsed_train_sec",
                                            "saved_at", "save_reason")}
            info["checkpoint_file"] = last_ckpt.name
            info["checkpoint_bytes"] = last_ckpt.stat().st_size
            (out_dir / "checkpoint_last.info.json").write_text(
                json.dumps(info, indent=2), encoding="utf-8")
            log_print(f"[save] reason={reason} step={step} tokens={tokens_seen:,} "
                      f"-> {last_ckpt} ({info['checkpoint_bytes'] / 1e9:.2f} GB) in {time.time() - t0:.1f}s")
            # milestone: hardlink (same fs) so it survives later os.replace overwrites
            if args.milestone_every_steps > 0 and step > 0 and step % args.milestone_every_steps == 0:
                dest = out_dir / f"checkpoint_step{step:07d}.pt"
                if not dest.exists():
                    try:
                        os.link(last_ckpt, dest)
                    except OSError:
                        shutil.copyfile(last_ckpt, dest)
                    log_print(f"[save] milestone -> {dest.name}")
                miles = sorted(out_dir.glob("checkpoint_step*.pt"),
                               key=lambda p: int(re.search(r"step(\d+)", p.name).group(1)))
                while len(miles) > max(1, args.keep_milestones):
                    old = miles.pop(0)
                    log_print(f"[save] pruning milestone {old.name}")
                    old.unlink(missing_ok=True)
        if distributed:
            dist.barrier()
        last_save_wall = time.time()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    leg_start_wall = time.time()
    last_save_wall = leg_start_wall - 1e9
    if args.save_at_start:
        save_checkpoint("initial_or_leg_start")

    log_path = out_dir / "train_log.jsonl"

    def emit_log(loss_avg, loss_ema, lr_now, grad_norm, tok_s):
        rec = {
            "event": "train_log",
            "ts": _now_iso(),
            "step": step,
            "tokens_seen": tokens_seen,
            "loss_avg": round(float(loss_avg), 5) if loss_avg is not None else None,
            "loss_ema": round(float(loss_ema), 5) if loss_ema is not None else None,
            "lr": lr_now,
            "grad_norm": round(float(grad_norm), 4) if grad_norm is not None else None,
            "tokens_per_sec": round(float(tok_s), 1) if tok_s else None,
            "elapsed_train_sec": round(elapsed_train_sec, 1),
            "elapsed_leg_sec": round(time.time() - leg_start_wall, 1),
        }
        if use_cuda:
            rec["cuda_mem_max_mb"] = int(torch.cuda.max_memory_allocated(device) / 1048576)
        if is_main:
            msg = (f"[train] step={step} tokens={tokens_seen:,} loss={loss_avg:.4f} "
                   f"ema={loss_ema:.4f} lr={lr_now:.3e} grad={grad_norm:.3f} "
                   f"{tok_s:,.0f} tok/s train={_fmt_hms(elapsed_train_sec)} leg={_fmt_hms(time.time() - leg_start_wall)}")
            if use_cuda:
                msg += f" mem={rec['cuda_mem_max_mb']}MB"
            if args.target_tokens > 0 and tok_s:
                eta = max(0, args.target_tokens - tokens_seen) / tok_s
                rec["eta_sec_to_target"] = round(eta, 1)
                msg += f" eta_to_target={_fmt_hms(eta)}"
            print(msg, flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(device)
        return rec

    model.train()
    loss_ema = None
    win_loss_sum, win_loss_n = 0.0, 0
    win_start_wall, win_start_step = time.time(), step
    last_log_wall = leg_start_wall

    _sdpa_cm = sdpa_backend_context(args.sdpa_backend)
    _sdpa_cm.__enter__()
    io_pool = ThreadPoolExecutor(max_workers=1)  # prefetch the next micro-batch off the main thread
    try:
        while True:
            if STOP_REQUESTED:
                log_print("[train] stop requested; exiting loop to save checkpoint")
                break
            if args.max_steps > 0 and step >= args.max_steps:
                break
            if args.target_tokens > 0 and tokens_seen >= args.target_tokens:
                break
            if args.max_minutes > 0 and (time.time() - leg_start_wall) >= args.max_minutes * 60:
                log_print(f"[train] leg time budget {args.max_minutes:.0f} min reached; stopping")
                break

            lr_now = lr_at_step(step, args, total_steps)
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            step_t0 = time.time()
            optimizer.zero_grad(set_to_none=True)
            step_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            fut = io_pool.submit(_fetch_micro_u16, loader, step, 0, rank, world_size,
                                 args.micro_batch, args.grad_accum)
            for micro_idx in range(args.grad_accum):
                batch_u16 = fut.result()
                if micro_idx + 1 < args.grad_accum:
                    fut = io_pool.submit(_fetch_micro_u16, loader, step, micro_idx + 1, rank,
                                         world_size, args.micro_batch, args.grad_accum)
                data = batch_u16.to(device).long()
                x = data[:, :-1].contiguous()
                y = data[:, 1:].contiguous()
                # DDP: only the last micro-batch of an accumulation window syncs
                # gradients (intermediate ones use no_sync to save bandwidth).
                sync_ctx = train_model.no_sync() if (distributed and micro_idx < args.grad_accum - 1) \
                    else contextlib.nullcontext()
                with sync_ctx:
                    if amp_dtype is None:
                        out = train_model(input_ids=x, return_hidden=True)
                        loss = chunked_cross_entropy(out["hidden"], model.emb.weight, y, args.ce_chunk_tokens)
                    else:
                        with torch.autocast(device_type=device.type, dtype=amp_dtype):
                            out = train_model(input_ids=x, return_hidden=True)
                            loss = chunked_cross_entropy(out["hidden"], model.emb.weight, y, args.ce_chunk_tokens)
                    (scaler.scale(loss / args.grad_accum) if scaler.is_enabled()
                     else loss / args.grad_accum).backward()
                step_loss_sum += loss.detach().float()  # GPU-side accumulate: no per-micro .item() sync
            step_loss = float(step_loss_sum.item()) / args.grad_accum

            if not math.isfinite(step_loss):
                raise FloatingPointError(f"non-finite loss at step {step}: {step_loss}")

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            step += 1
            tokens_seen += tokens_per_step
            step_dt = time.time() - step_t0
            elapsed_train_sec += step_dt

            loss_ema = step_loss if loss_ema is None else 0.98 * loss_ema + 0.02 * step_loss
            win_loss_sum += step_loss
            win_loss_n += 1

            now = time.time()
            due_log = (step % max(1, args.log_every_steps) == 0) or \
                      (args.log_every_sec > 0 and now - last_log_wall >= args.log_every_sec)
            if due_log:
                dt_win = now - win_start_wall
                tok_s = ((step - win_start_step) * tokens_per_step / dt_win) if dt_win > 0 else 0.0
                emit_log(win_loss_sum / max(1, win_loss_n), loss_ema, lr_now,
                         float(grad_norm) if grad_norm is not None else 0.0, tok_s)
                win_loss_sum, win_loss_n = 0.0, 0
                win_start_wall, win_start_step = now, step
                last_log_wall = now

            due_save = (args.save_every_steps > 0 and step % args.save_every_steps == 0) or \
                       (args.save_every_minutes > 0 and now - last_save_wall >= args.save_every_minutes * 60)
            if due_save:
                save_checkpoint("periodic")
    except BaseException:
        log_print(f"[train] exception at step={step}; attempting emergency checkpoint")
        try:
            save_checkpoint("exception_emergency")
        except Exception as save_err:
            print(f"[train] emergency save failed: {save_err!r}", flush=True)
        raise
    finally:
        io_pool.shutdown(wait=False)
        _sdpa_cm.__exit__(None, None, None)

    save_checkpoint("leg_end_final")
    log_print(f"[train] leg finished cleanly step={step} tokens={tokens_seen:,} "
              f"train_total={_fmt_hms(elapsed_train_sec)} leg={_fmt_hms(time.time() - leg_start_wall)}")
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
