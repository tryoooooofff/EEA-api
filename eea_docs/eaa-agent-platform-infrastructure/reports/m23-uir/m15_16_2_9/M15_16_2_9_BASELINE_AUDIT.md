# NLA M15.16.2.9 — Phase 0 Audit & Mathematical Baseline Reproduction

- **Execution:** Strict CPU-only (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`)

- **Original `m15_16_2_heldout_140q.jsonl`:** Untouched (`sha256: 0ed79e6eb304c87639fd27da1ebb199c190b9d1c463591eb9439aeb7101752b7`)

- **Protected `SHA256SUMS`:** `m15_16_2` (`25/25`), `m15_16_2_7` (`57/57`), `m15_16_2_8` (`47/47`) — all `PASS`


## 1. Reproduced Mathematical Baselines

| Benchmark | `n` | `A0_Neural` | `M15_5_Det` | `M15_13_Full_ABCDEF` | `M15_16_2_CPU_Pilot (16-step)` | `M15_13` Multi-Step | `M15_13` Op Acc | `M15_13` Role Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m15_13_dev_22` | 22 | 0.1818 | 0.2727 | **0.5000** | 0.0000 | 0.0000 | 0.6552 | 0.9706 |
| `m15_13_diagnostic_22` | 22 | 0.1818 | 0.1818 | **0.7273** | 0.0455 | 0.2500 | 0.7143 | 0.9000 |
| `m15_8_dev_80q` | 80 | 0.0875 | 0.1125 | **0.1875** | — | — | — | — |
| `m15_8_blind_250q` | 250 | 0.0720 | 0.1000 | **0.1520** | — | — | — | — |
| `m15_16_2_dev_60q` | 60 | 0.1667 | 0.0500 | **0.2167** | 0.0333 | 0.0000 | 0.3516 | 0.7744 |

## 2. M15.16.2.8 `D_joint_pred_arg (s44)` Verification & Zero-Shot Math Probe

- **`PredDev80` (`n=80`):** `pred_em=0.9500`, `norm_action_acc=0.9625`, `sense_acc=0.9625`.

- **Direct Math Word-Problem Probe Observation:** Because `D_joint_pred_arg` was trained on single-event logistics/telemetry sentences (`PredTrain160`), zero-shot application to multi-clause math problems predicts a single logistics-biased action/sense and cannot represent comparison (`more than`/`fewer than`), arithmetic rates, or multi-predicate equations — confirming the exact need for M15.16.2.9 Mathematical Semantic IR + Predicate-Conditioned Quantity Grounding.
