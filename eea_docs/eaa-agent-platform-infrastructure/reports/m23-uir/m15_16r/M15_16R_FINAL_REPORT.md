# NLA M15.16R Final Recovery Report

- **Final Classification**: **`BLOCKED — ORIGINAL ASSETS UNAVAILABLE`**
- **Branch**: `arena/1da1aa1e-eea` (`0ad4a40a79cfbacf51a5661fbaa0ec95ac7b00e3`)
- **Resource Policy Compliance**: Executed strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`); zero GPU/TPU initialization or formal training.

---

## 1. Recovery Summary
- **Exhaustive Source Search (`M15_16R_SOURCE_AUDIT.md`)**:
  - Audited local filesystem (`/home/user/EEA`, `/home/user`, `/tmp`, `/tmp/arena-workspace`, `/var/tmp`, `/mnt`, `/opt`), `.git/fsck --unreachable --dangling` (`99` unreachable objects), `.git/logs`, GitHub PR #16 (`m15_16_files: []`), all `tryoooooofff/EEA` branches/tags/releases, and `tryoooooofff/nla-model-assets` (`d7841a5`).
  - **Finding**: Original M15.16 files (`training/nla/m23-uir/m15_16/` and `reports/m23-uir/m15_16/`) were never committed to PR #16 (`bf38e5d` -> `0ad4a40`) when the prior container rolled over, and do not exist in any accessible Git object, remote repository, release, or local cache.
- **No Fabrication Rule Enforced**: Zero substitute datasets, model files, configs, or logs were reconstructed. `m15_16_heldout_140q.jsonl` (`917fe9bc5bbb9de6bc04a565c5a470f0291922d2bea72281bcf0a52dc0be2fa7`) is reported honestly as **`NOT RECOVERED`**.
- **Surviving Prerequisites Verified (`11 / 11` `EXACT`)**:
  - `S2-12M` backbone (`a604e35aa81a7f8e70a94eebb6b10d0c2b1336a7cb7ac111d41f3e734e6fc037`)
  - `s2_bilingual_12k.json` tokenizer (`fbe3424c9418923896d1488cad9342a4c2ebc528eab921538b3022260c2c2a02`)
  - `M15_5_DualMode-seed43.pt` (`81b79a5ec2357f251b6dcf2a4318019079304e3f5468e55e5a4ffc71ac5e3264`)
  - `M15.13` Modules A–D, `M15.14` Modules C–D, `m15_14_heldout_80q.jsonl`, and `m15_14/final_heldout_evaluation.json`.
- **Environment & Clean-Directory CPU Check (`M15_16R_CPU_VERIFICATION_REPORT.md`)**:
  - Original `/tmp/venv_m15_16` was absent. Created a new documented CPU recovery environment `/tmp/venv_m15_16r` (`torch 2.15.0+cu132`, `cuda_available: False`, `numpy 2.4.6`, `sympy 1.14.0`, `tokenizers`, `scipy`, `pyyaml`).
  - Clean-directory restore simulation verified exact SHA-256 identity and CPU load/encode (`273.2 ms`) for `S2-12M` (`16,611,968` encoder+MLM params) + `s2_bilingual_12k.json`.

---

## 2. Final Recovery Matrix (M15.16 Target Artifacts)

| Asset group | Required | Recovered | Exact identity verified |
|---|---:|---:|---:|
| Model source (`m15_16_model.py`) | 1 | 0 | 0 |
| Dataset files (`train 3,048`, `dev_60q`, `heldout_140q`) | 3 | 0 | 0 |
| Configurations (`training_config.yaml`, `curriculum_stages.yaml`, `run_ddp_2xt4.sh`) | 3 | 0 | 0 |
| Training scripts (`dataset.py`, `losses.py`, `train_ddp.py`) | 3 | 0 | 0 |
| Evaluation scripts (`verification.py`, `eval.py`, `infer_export.py`) | 3 | 0 | 0 |
| Checkpoints (M15.16 pilot / FP16 export) | 1 | 0 | 0 |
| Original reports (`M15_16_FINAL_REPORT.md`, manifests, etc.) | 1 | 0 | 0 |
| CPU pilot artifacts (`cpu_pilot_results.json`) | 1 | 0 | 0 |
| DDP smoke artifacts (`cpu_ddp_smoke/training_metrics.json`) | 1 | 0 | 0 |
| **Prerequisite Assets (`S2-12M`, Tokenizer, `M15.5`, `M15.13`, `M15.14`)** | **11** | **11** | **11 (`EXACT`)** |

---

## 3. Minimum User Action to Proceed
See `M15_16R_RESTORE_INSTRUCTIONS.md`:
1. Restore the original `m15_16/` and `reports/m23-uir/m15_16/` directories from pre-merge Arena turn-1 persistence (verifying `m15_16_heldout_140q.jsonl` SHA-256 = `917fe9bc5bbb9de6bc04a565c5a470f0291922d2bea72281bcf0a52dc0be2fa7`), **OR**
2. If that pre-merge snapshot is permanently unavailable, explicitly authorize a clean rebuild milestone (`M15.16.2`) starting from the verified `S2-12M` + `M15.14` prerequisites with a newly sealed held-out hash.
