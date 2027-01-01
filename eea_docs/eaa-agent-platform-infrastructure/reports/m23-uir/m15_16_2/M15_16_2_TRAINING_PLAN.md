# NLA M15.16.2 Formal 2× NVIDIA T4 DDP Training Plan

> **Important Note on Estimates vs Measurements**: Formal GPU training has **NOT** been run in this CPU-only environment (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`). All T4×2 throughput, VRAM, and final accuracy numbers below are **engineering estimates**, whereas CPU smoke, DDP Gloo sync, parameter counts, and FP16 export sizes are **measured** in `M15_16_2_TRAINING_DRY_RUN.md`.

## 1. Launch Commands (2× NVIDIA T4, `nccl`, `FP16 AMP`)
```bash
cd eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2

# Recommended Main Run (top3_unfrozen, 20 epochs, effective batch 96)
bash configs/launch_t4x2_ddp.sh configs/m15_16_2_main.yaml

# Conservative Fallback (top2_unfrozen, 16 epochs, lower backbone LR)
bash configs/launch_t4x2_ddp.sh configs/m15_16_2_conservative.yaml

# Parameter-Efficient Adapter Ablation (rank=16 residual adapters)
bash configs/launch_t4x2_ddp.sh configs/m15_16_2_adapter_ablation.yaml
```

## 2. Resume Command
```bash
torchrun --standalone --nproc_per_node=2 m15_16_2_train_ddp.py \
  --config configs/m15_16_2_main.yaml \
  --device cuda --backend nccl \
  --resume checkpoints/main_t4x2/checkpoint_latest.pt \
  --export-fp16 checkpoints/m15_16_2_infer_fp16.pt
```

## 3. Resource & Schedule Estimates (T4×2, 16 GB VRAM each)
- **Measured Model Size**: `19,482,109` total params (including unused frozen `mlm_*` head; `6,569,661` trainable in `top3_unfrozen`, `5,336,701` in `top2_unfrozen`, `2,948,653` in `adapter`); `39,028,303` bytes (`37.2 MB`) exported FP16.
- **Batching**: `batch_size=24` per GPU × `2` GPUs × `grad_accum=2` = effective batch `96`, length-bucketed (`BucketBatchSampler`, `max_len=256`).
- **Estimated peak VRAM**: `~1.8–3.2 GB / GPU` with `FP16 AMP` (well within `16 GB` T4 limit).
- **Estimated wall time (`3,497` examples × `20` epochs)**: `~8–15 minutes` on `2× NVIDIA T4`.
- **Three-Stage Curriculum (`configs/m15_16_2_curriculum_stages.yaml`)**:
  1. Stage 1 (`epochs 1–4`, `frozen`): align pointer/IR/span heads (`lr_head=5e-4`).
  2. Stage 2 (`epochs 5–14`, `top2_unfrozen`): contextual entity/coref + conditions + DAG (`lr_bb=3e-5`, `lr_head=3.5e-4`).
  3. Stage 3 (`epochs 15–20`, `top3_unfrozen`): clarification, minimal contrasts & multi-output (`lr_bb=5e-5`, `lr_head=2.5e-4`).

## 4. Formal Post-Training Evaluation (User Run Only)
```bash
# Dev60 Check
python m15_16_2_eval.py --checkpoint checkpoints/m15_16_2_infer_fp16.pt --data data/m15_16_2_dev_60q.jsonl --device cuda

# Final Sealed Held-Out140 Check (run once after training finishes)
python m15_16_2_eval.py --checkpoint checkpoints/m15_16_2_infer_fp16.pt --data data/m15_16_2_heldout_140q.jsonl --device cuda
```
