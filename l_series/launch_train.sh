#!/usr/bin/env bash
# Kaggle 2xT4 launch wrapper for L-series step-1 pretraining.
# EDIT the three dataset mount paths below, then run examples:
#   bash l_series/launch_train.sh                                  # fresh leg, unbounded
#   bash l_series/launch_train.sh --max-minutes 660                # one ~11h leg, auto-stop + final save
#   bash l_series/launch_train.sh --max-minutes 660 \
#       --resume /kaggle/input/<your-output-dataset>/checkpoint_last.pt
set -euo pipefail

cd "$(dirname "$0")/.."   # repo root

# Kaggle 2xT4: some hosts have PCIe topologies where NCCL P2P hangs at the
# first allreduce (GPUs at 0% util, step 0 never completes). Disabling P2P/IB
# by default costs little here (one allreduce per optimizer step vs seconds
# of compute); override with NCCL_P2P_DISABLE=0 if your host supports P2P.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"

exec torchrun --standalone --nproc_per_node="${NPROC:-2}" l_series/train.py \
  --zh-dir /kaggle/input/REPLACE_ME/l-zh-wiki \
  --zh-dir /kaggle/input/REPLACE_ME/l-zh-opencsg-1 \
  --en-dir /kaggle/input/REPLACE_ME/fineweb-edu-shards \
  --code-dir /kaggle/input/REPLACE_ME/l-code-stackedu-python \
  --out-dir /kaggle/working/l02b-v1-run \
  --seq-len 2048 \
  --micro-batch 4 \
  --grad-accum 4 \
  --lr 3e-4 \
  --min-lr 3e-5 \
  --warmup-steps 200 \
  --schedule wsd \
  --save-every-minutes 15 \
  --save-every-steps 500 \
  "$@"
