# NLA M15.16.2.4 Final Report — Boundary Grounding & Recurrent Working Memory (CPU-Only)

**Classification**: **`PARTIAL`**  
**Release Tag**: `NLA-M15.16.2.4-WorkingMemory-v1.0`  
**Execution Mode**: Strict CPU-only (`CUDA_VISIBLE_DEVICES=""`, 2 vCPU Intel Xeon @ 2.60GHz, 3.8 GiB RAM, max RSS `1.66 GB`).  
**Protected Assets**: All `31/31` M15.16.2.3 SHA-256 checksums preserved; `M15.16.2 Held-out140` untouched; `sealed_heldout_200_labels.jsonl` and `blind_ood_160_labels.jsonl` evaluated in a **single pass after configuration freeze** and excluded from Git/public release.

---

## 1. Executive Summary & Classification

M15.16.2.4 investigated two coupled hypotheses on strict CPU-only budgets (`<= 2M` trainable params):
1. **Stage-1 Entity-Boundary Correction**: Joint 2D span-pair coupling (`B_biaffine_span`, `1.77M` params) solves M15.16.2.3 `R1`'s `60/120` trailing-subword boundary clips better than token-level BIO-E CRF (`B_crf_bio`).
   - **Result**: **Confirmed**. `B_biaffine_span` improved `frozen_s2_12m` Dev120 3-seed mean `frame_em` from `0.2500` (`R1` 3-seed mean; `0.3083` peak) to **`0.3778`** (`s44=0.4333`, `avg_core_f1=0.8803–0.8866`), and generalized out-of-distribution on **Sealed (`200`)** (`0.2217 -> 0.2633` 3-seed mean, peak `0.2800`) and **Blind OOD (`160`)** (`0.1708 -> 0.2146` 3-seed mean, peak `0.2437`). `B_crf_bio` collapsed (`Dev120 0.1417`, `Sealed 0.1700`, `Blind 0.0875`) due to `O`-tag dominance (~75% of tokens).
2. **Stage-2 Recurrent Working Memory Controller (`<= 1.44M` params)**: A compressed, bounded-RAM Working Memory (`compressed_wm_retrieval`) with explicit `RETRACT`/`REVISE`, source-span preservation, verify-before-update gating, and adaptive stopping iteratively repairs errors without regressing initially exact frames.
   - **Result**: **Partially Confirmed with Key Mechanistic Discovery**.
     - **In-sample controller (`ctrl_compressed_retrieval_s43`)** trained on Stage-1 `train_480` saw `0/480` initial errors (`100%` Stage-1 train EM vs `37.5%` Dev120 EM), learning `verify=1.000, stop=0.999` (`0` Dev corrections, `0` regressions). Yet out-of-distribution on **Sealed (`200`)** it achieved **`0.2400 -> 0.2600 (+2.00 pp)` with `0/48` regressions (`4` corrections)**!
     - **Out-of-Fold (OOF) Error-Exposed Controllers (`Phase 4B` & `Phase 4C`)**: Exposing the controller via 4-fold OOF (`Phase 4B`: random folds, `97.7%` init EM; `Phase 4C`: entity-disjoint folds, `24.6%` init EM) + step-0 corruption enabled genuine multi-step repair:
       - `Dev120` core F1 rose from `0.8785` to **`0.8953`** (`ed_oof_s44`) and **`0.8919`** (`oof_s44`);
       - Independent zero-leakage **`Challenge60`** tripled from `0.0333` to **`0.1000`** (`F1: 0.5736 -> 0.6203`);
       - **Corrupted step-0 WM recovery** rose from `0.0333` to **`0.1750` (`F1: 0.4220 -> 0.8314`)**;
       - **Blind OOD (`160`)** `oof_compressed_retrieval_s44` (`d=4`) gained **`+3.75 pp` (`0.2000 -> 0.2375`, `8` corrected vs `2` regressed)** and `ed_oof_compressed_retrieval_s44` (`d=4`) gained **`+2.50 pp` (`0.2000 -> 0.2250`, `F1=0.8647`)**;
       - **Verify-before-update** proved causally essential: ablating it (`oof_abl_no_verify_s43`) collapsed Dev120 (`0.2083`, `24/45` regressions), Sealed (`0.1700`, `18/48` regressions), and Blind OOD (`0.1562`, `15/32` regressions).
   - **Why `PARTIAL` (Honest Gaps)**:
     - Single-pass Stage-1 `B_biaffine_span` (`s44/s45`) still matches or edges Stage-1+WM on absolute EM (`Sealed 0.2800` vs `0.2600`; `Blind 0.2437` vs `0.2375`), because recurrent controller corrections (`4–12`) are partially offset by regressions (`0–9`) when OOF error base rates are high (`Phase 4C`/`4D`).
     - Chinese (`zh`) exact frame match remains weak (`Dev120 0.0385`, `Sealed 0.0667–0.1556`, `Blind 0.0000–0.0833`).
     - **Active Research Time Disclosure**: Real logged active execution time is **`~91.4` active minutes** (`5,478+` seconds across Phases 1–7, strictly recorded from real timestamps without padding/sleeping), below the `360`-minute target due to finite turn-based sandbox session ceilings and per-command timeouts.

---

## 2. Timestamped Research Activity Ledger Summary (`activity_ledger.json`)

| Phase | Activity | Active Min | Key Artifact |
|---|---|---:|---|
| Phase 1 | Verify `31/31` M15.16.2.3 SHA-256 & reproduce Dev120 `R1` baselines | 0.10 | `phase1_baseline_repro.json` |
| Phase 2 | Entity-boundary CRF-BIO & Biaffine (3 seeds S2 + Exp6) + det. postproc | 19.23 | `phase2_boundary_results.json` |
| Phase 3 | Train 14 Recurrent WM Controllers (strategies, 6 ablations, 3 seeds, 3 inits) | 16.41 | `phase3_controller_training.json` |
| Phase 4 | Evaluate Matrices A–E (`depths 1..32`, budgets `128/256/512`, cohorts, Challenge60) | 0.80 | `phase4_matrices_results.json` |
| Phase 4B | 4-fold OOF Stage-1 error exposure + OOF controller depth/ablation/corruption | 22.49 | `phase4b_oof_repair_results.json` |
| Phase 4C | Entity-Disjoint 4-fold OOF (`0` entity overlap) + controller/ablation suite | 27.30 | `phase4c_entity_disjoint_oof_results.json` |
| Phase 4D | Pre-revision Verify/Stop calibration + `R1->WM` probe | 0.11* | `phase4d_calib_and_r1_results.json` |
| Phase 5 | Downstream `M15.16.2 Dev60` (`48` & `160` steps) + 2-vCPU RAM/scaling profile | 4.21 | `phase5_downstream_and_profiling.json` |
| Phase 5B | Per-iteration trajectory & error forensics on Dev120 & Challenge60 | 0.13 | `phase5b_trajectory_forensics.json` |
| Phase 6 | Configuration freeze + ONE-TIME Sealed (`200`) & Blind (`160`) evaluation | 0.56 | `phase6_sealed_and_blind_results.json` |
| Phase 7 | Reproducibility, SHA-256 preservation, leakage audit & release manifest | ~0.05 | `phase7_audit.json`, `SHA256SUMS` |

*\*Note: Phase 4D's initial `652.7s` (~10.9 min) training run exited at the final `R1` checkpoint path lookup before logging to `record_activity`; only completed `record_activity` runs (`~91.9` min total) are summed in `activity_ledger.json`.*

---

## 3. Stage-1 Boundary Grounding Results (Dev120, Sealed200, Blind160)

| Model (`frozen_s2_12m` unless noted) | Params | Dev120 EM / F1 | Sealed200 EM [95% CI] / F1 | Blind160 EM [95% CI] / F1 |
|---|---:|---|---|---|
| `R1_role_grounding` (M15.16.2.3, `s43` / 3-seed mean) | 1,831,158 | `0.3083` (`0.2500`) / `0.8446` | `0.2050` (`0.2217`) / `0.8217` | `0.1625` (`0.1708`) / `0.7907` |
| **`B_biaffine_span_s43`** | **1,773,554** | `0.3750` / `0.8785` | `0.2400 [0.180, 0.300]` / `0.8661` | `0.2000 [0.138, 0.263]` / `0.8445` |
| **`B_biaffine_span_s44`** | **1,773,554** | **`0.4333`** / **`0.8866`** | `0.2700 [0.210, 0.335]` / `0.8590` | **`0.2437 [0.181, 0.319]`** / `0.8634` |
| **`B_biaffine_span_s45`** | **1,773,554** | `0.3250` / `0.8758` | **`0.2800 [0.215, 0.345]`** / `0.8587` | `0.2000 [0.138, 0.256]` / **`0.8752`** |
| `B_biaffine_span` 3-seed mean | 1,773,554 | **`0.3778`** / **`0.8803`** | **`0.2633`** / `0.8613` | **`0.2146`** / `0.8610` |
| `exp6_joint_top3 \| B_biaffine_span_s43` | 1,773,554 | `0.3583` / `0.8604` | `0.1950 [0.140, 0.255]` / `0.8257` | `0.1437 [0.094, 0.206]` / `0.8339` |
| `B_crf_bio` (`s43` / Dev 3-seed mean, negative) | 1,773,122 | `0.1500` (`0.1417`) / `0.6448` | `0.1700 [0.120, 0.225]` / `0.6416` | `0.0875 [0.050, 0.131]` / `0.6166` |
| `HYBRID_DETERMINISTIC_POSTPROC_DIAGNOSTIC_NON_NEURAL` | N/A | `0.5167` *(non-neural)* | — | — |
| `RULE_DIAGNOSTIC_NON_NEURAL` | N/A | — | `0.1700` *(non-neural)* | `0.1562` *(non-neural)* |

---

## 4. Recurrent Working Memory Matrices A–E & Out-of-Distribution Generalization

### 4.1 Matrix A & B — Depth Scaling (`1..32`) & Memory Strategy Comparison (`oof_*_s43/s44`, Dev120)

| Strategy | Depth 1 EM / F1 | Depth 4 EM / F1 | Depth 16 EM / F1 | Depth 32 EM / F1 | Ser. Tok (d1 -> d32) | Struct. RAM 30ex (d1 -> d32) |
|---|---|---|---|---|---|---|
| `oof_full_history_s43` | `0.3667 / 0.8785` | `0.3667 / 0.8798` | `0.3667 / 0.8707` | `0.3667 / 0.8707` | `85.6 -> 808.4` | `193.0 KB -> 3,107.1 KB` (16.1x) |
| `oof_compressed_wm_s43` | `0.3583 / 0.8772` | `0.3667 / 0.8861` | `0.3667 / 0.8815` | `0.3667 / 0.8815` | `75.7 -> 245.9` | `192.0 KB -> 204.1 KB` (1.06x) |
| **`oof_compressed_retrieval_s44`** | `0.3667 / 0.8907` | **`0.3750 / 0.8919`** | **`0.3750 / 0.8822`** | **`0.3750 / 0.8822`** | **`75.3 -> 246.5`** | **`192.0 KB -> 204.2 KB` (1.06x)** |
| `freetext_summary_s43` (`Phase 4`) | `0.3750 / 0.8744` | `0.3750 / 0.8744` | `0.3750 / 0.8744` | `0.3750 / 0.8744` | `—` | bounded |

*Throughput on 2-vCPU Xeon @ 2.60GHz (`oof_compressed_retrieval_s44`)*: `2,545.6 ex/s` (`0.39 ms/ex`) at depth 1; **`724.4 ex/s` (`1.38 ms/ex`) at depth 4**; `92.3 ex/s` (`10.84 ms/ex`) at depth 32.

### 4.2 Causal Ablations (`Matrix E`) & Training Regime Discovery (`Dev120`, `Challenge60`, `Sealed200`, `Blind160`)

| Controller (`depth=4`, initialized on `B_biaffine_span_s43`) | Dev120 EM / F1 (corr / regr) | Challenge60 EM / F1 | Sealed200 EM / F1 (corr / regr) | Blind160 EM / F1 (corr / regr) |
|---|---|---|---|---|
| Stage-1 `B_biaffine_span_s43` (Init Baseline) | `0.3750 / 0.8785` | `0.0333 / 0.5736` | `0.2400 / 0.8661` | `0.2000 / 0.8445` |
| `ctrl_compressed_retrieval_s43` (In-sample `train480`) | `0.3750 / 0.8730` (`0/0`) | `0.0333 / 0.5807` | **`0.2600 / 0.8560`** (`4/0`) | `0.2000 / 0.8432` (`2/2`, `d16: 0.2062`) |
| `oof_compressed_retrieval_s44` (Random 4-fold OOF) | **`0.3750 / 0.8919`** (`5/5`) | `0.0500 / 0.6018` | `0.2450 / 0.8545` (`6/5`) | **`0.2375 / 0.8424`** (`8/2`) |
| `ed_oof_compressed_retrieval_s44` (Entity-Disjoint OOF) | **`0.3750 / 0.8953`** (`6/6`) | **`0.0833 / 0.6073`** (`s43: 0.1000/0.6203`) | `0.2550 / 0.8657` (`12/9`) | `0.2250 / 0.8647` (`10/6`) |
| `oof_full_history_s43` (No compression) | `0.3667 / 0.8798` (`2/3`) | `0.0333 / 0.6064` | `0.2250 / 0.8384` (`4/7`) | `0.2125 / 0.8387` (`6/4`) |
| `oof_compressed_wm_s43` (No retrieval) | `0.3667 / 0.8861` (`3/4`) | `0.0500 / 0.5956` | `0.2500 / 0.8585` (`6/4`) | `0.2125 / 0.8445` (`6/4`) |
| **`oof_abl_no_verify_s43` (No verify gate)** | **`0.2083 / 0.8497` (`4/24`)** | `0.0333 / 0.5995` | **`0.1700 / 0.8144` (`4/18`)** | **`0.1562 / 0.8321` (`8/15`)** |
| `oof_abl_no_retract_revise_s43` | `0.3583 / 0.8849` (`0/2`) | `0.0500 / 0.6367` | — | — |
| `oof_abl_no_adaptive_stop_s43` | `0.3167 / 0.8780` (`4/11`) | `0.0667 / 0.6191` | — | — |

### 4.3 Corrupted Working Memory Recovery (`Phase 4` vs `4B` vs `4C`, Dev120 `corrupt_step0=True`)
- Without error-exposure (`Phase 4`): `depth=4` `EM=0.0333, F1=0.4220` (`41/45` regressed).
- With OOF + `15%` corruption exposure (`Phase 4B`): `depth=4` **`EM=0.1750 (+14.2 pp), F1=0.8314 (+40.9 F1)`** (`4/75` corrected, `28/45` regressed).
- Entity-Disjoint OOF (`Phase 4C`): `depth=4` `EM=0.1500, F1=0.8234`.

---

## 5. Downstream Integration (`M15.16.2 Dev60`, 160 CPU Steps)

- `m16_2_baseline_s2_160steps`: `ver_em=0.0833`, `goal_op_acc=0.1538`, `loss -> 0.2695` (`33.6s`).
- **`m16_2_biaffine_stage1_160steps`**: **`ver_em=0.1167 (+3.34 pp)`**, **`goal_op_acc=0.2418 (+8.80 pp)`**, `loss -> 0.2586` (`34.9s`).
- `m16_2_wm_ed_oof_d4_160steps`: `ver_em=0.0833`, `goal_op_acc=0.1868 (+3.30 pp)`, `loss -> 0.2551` (`39.2s`).
- `m16_2_wm_oof_d4_160steps`: `ver_em=0.0500`, `goal_op_acc=0.0440`, `loss -> 0.7411` (`39.6s`).

---

## 6. Key Failure Modes & Next Priorities

1. **In-sample Stage-1 overfitting masked errors**: Stage-1 `B_biaffine_span` hits `100.0%` EM on `train_480` vs `37.5%` on Dev120 (`97.7%` on random 4-fold OOF vs `24.6%` on entity-disjoint 4-fold OOF). Training controllers on properly calibrated OOF mixtures (~50–60% exact / ~40–50% error) is essential for verify/stop calibration.
2. **Chinese (`zh`) boundary & compound-span recall**: `zh` EM (`0.0385–0.1556`) lags English (`0.30–0.55`) across all models due to sparse Chinese training volume (`110/480`) and character/subword boundary ambiguity.
3. **Next Step (M15.16.2.5)**: Calibrated mixed-regime OOF training (`50%` exact / `50%` error) + Chinese compound-span augmentation + direct `H_span` joint fine-tuning.
