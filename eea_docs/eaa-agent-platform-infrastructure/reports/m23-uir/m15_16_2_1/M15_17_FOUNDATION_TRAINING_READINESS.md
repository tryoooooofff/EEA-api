# NLA M15.17 Foundation Pretraining Readiness Report

**Status**: **READY_FOR_USER_2XT4_FOUNDATION_PRETRAINING** (CPU research, corpus, eval, checkpointing, and preservation complete; **zero GPU/TPU formal training executed by agent**)

## 1. Verification Checklist
- [x] Strict CPU-only compliance verified (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`)
- [x] Original `S2-12M` (`a604e35aa81a...`) & `s2_bilingual_12k.json` (`fbe3424c9418...`) hashes verified & untouched
- [x] Preserved `M15.16.2` codebase & sealed `M15.16.2 Held-out140` untouched
- [x] Dedicated foundation eval suite created (`foundation_dev_pairs.jsonl` `60`, sealed `foundation_heldout_pairs.jsonl` `120` SHA-256 `f3d754bbcfa1473dd8dbd2eebe601a3698dbe892f2ea6327d011a31c20f48ee6`, `all_zero_leakage: true`)
- [x] Bilingual UD + authored foundation corpus built (`18,618` prose, `400` val, `2,132` pairs, `foundation_data_manifest.json`)
- [x] All 8 controlled CPU ablations + `--resume` continuity (`step 60 -> 120`) + downstream `M15.16.2` integration diagnostics verified
- [x] Compact FP16 candidate archives (`m15_16_2_1_exp8_joint_full_fp16.zip`, `m15_16_2_1_exp6_joint_top3_fp16.zip`), `SHA256SUMS`, and `artifact_manifest.json` preserved & verified via clean-directory archive recovery

## 2. Exact User Launch Command (`2× NVIDIA T4` Formal Foundation Pretraining)
When ready on a `2× T4` host, the user can launch formal foundation pretraining using the verified `m15_16_2_1_trainer.py` entrypoint (removing the CPU-only override or scaling steps/batch size on `2× T4` DDP):
```bash
# Example single-GPU/adapted formal foundation run starting cleanly from frozen S2-12M:
python eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_1/m15_16_2_1_trainer.py \
  --run-name formal_s2_12m_foundation_v1 \
  --objective joint \
  --update-mode full \
  --steps 12000 \
  --batch-size 64 \
  --seq-len 192 \
  --lr 1.5e-4 \
  --out-json eaa-agent-platform-infrastructure/reports/m23-uir/m15_16_2_1/formal_foundation_results.json
```
*(Note: For multi-GPU DDP scaling beyond 1 GPU and `torch.cuda.amp.autocast(dtype=torch.float16)`, adapt `m15_16_2_1_trainer.py` with `DistributedDataParallel` following the verified `m15_16_2_train.py` DDP pattern.)*
