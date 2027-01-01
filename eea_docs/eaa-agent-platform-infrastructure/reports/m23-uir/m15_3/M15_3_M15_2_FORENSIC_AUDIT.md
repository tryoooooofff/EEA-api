# M15.3 Forensic Audit of M15.2 (`M15_3_M15_2_FORENSIC_AUDIT.md`)

**Status**: `VERIFIED` (Parts 0.1, 1.1, 1.2, and 1.3 completed: `B0/A4` vs `M15_2_B4` reproduced across all 3 seeds `17, 29, 43` in `m15_3/checkpoints/baselines/`, plus full audit of preserved `m15_2` traces & JSONs).

---

## 0. Balanced 3-Seed Baseline Comparison (`B0/A4` vs `M15_2_B4`, Seeds `17, 29, 43`)

Reproduced cleanly from frozen `E5_MicroCoT-seed43.pt` -> `M15_V3_Full_repro-seed43.pt` -> `M15_1_A4_repro-seed{17,29,43}.pt` (`B0`) vs `M15_2_B4-seed{17,29,43}.pt` (`B4`) under identical `eval_m15_2.py` evaluation:

| Model (3 Seeds `17, 29, 43`) | Suite | Pass-1 Acc | Final Acc | Delta | False Rev Rate | Static Loc Exact | Rollback Triggers |
|---|---|---:|---:|---:|---:|---:|---:|
| **`B0_A4` (M15.1)** | `m15_2_200q` | `0.1800 ± 0.0050` | `0.1917 ± 0.0076` | `+0.0117 ± 0.0126` | `0.0461` | `0.0000` | `0.00` |
| **`M15_2_B4` (M15.2)** | `m15_2_200q` | `0.1983 ± 0.0076` | `0.2067 ± 0.0144` | `+0.0083 ± 0.0076` | `0.0000` | `0.0486` | `11.00` |
| **`B0_A4` (M15.1)** | `m15_1_200q` | `0.2033 ± 0.0029` | `0.2067 ± 0.0076` | `+0.0033 ± 0.0058` | `0.0982` | `n/a` | `0.00` |
| **`M15_2_B4` (M15.2)** | `m15_1_200q` | `0.2017 ± 0.0058` | `0.1950 ± 0.0050` | `-0.0067 ± 0.0076` | `0.0411` | `n/a` | `4.67` |

*Note*: Reproduced `M15_2_B4` keeps zero false reversals on `m15_2_200q` (`0.0000`), but static localization stays weak (`0.0486`) and overall `delta` remains `< +0.01` (`0.2067` final on `m15_2_200q`, `0.1950` on `m15_1_200q`), confirming the need for M15.3's architectural & objective redesign.

---

## 1. Checkpoint & Artifact Provenance Audit (Part 0.1)

| Artifact | Expected Path | On-Disk Status | Notes |
|---|---|---|---|
| `E5_MicroCoT-seed43.pt` | `m14/stage2/checkpoints/E5_MicroCoT-seed43.pt` | **PRESENT** (`11,244,747 B`, SHA-256 `8ea399f8...001113d`) | Frozen M14 baseline |
| `stage7_A3_adapter_replay_seed17.pt` | `m14/stage2/checkpoints/stage7_A3_adapter_replay_seed17.pt` | **PRESENT** | Frozen M14 Stage 7 |
| `E5_CorefCombined-seed43.pt` | `m13_rel/checkpoints/E5_CorefCombined-seed43.pt` | **PRESENT** | Frozen M13 relational core |
| `M15_V3_Full-seed43.pt` | `m15/checkpoints/M15_V3_Full-seed43.pt` | **ABSENT** (`.gitignore`-excluded) | Reproducing in `m15_3/checkpoints/baselines/M15_V3_Full_repro-seed43.pt` |
| `M15_1_A4-seed{17,29,43}.pt` | `m15_1/checkpoints/M15_1_A4-seed*.pt` | **ABSENT** (`.gitignore`-excluded) | Reproducing in `m15_3/checkpoints/baselines/M15_1_A4_repro-seed{17,29,43}.pt` |
| `M15_2_B4-seed{17,29,43}.pt` | `m15_2/checkpoints/M15_2_B4-seed*.pt` | **ABSENT** (`.gitignore`-excluded) | Reproducing in `m15_3/checkpoints/baselines/M15_2_B4-seed{17,29,43}.pt` |
| `m15_2_unseen_200q.jsonl` & `traces/` | `m15_2/artifacts/` & `reports/m23-uir/m15_2/traces/` | **PRESENT** (SHA-256 `dfa6b1f8...4e6c882e`) | Preserved untouched; source for Stages 0.2 & 0.3 |

---

## 2. Why M15.2's Reported Localization Looked Higher Than Its True Causal Skill (Part 1.2)

### Bug #1: Static Subset Filtering in `eval_m15_2.py`
In `eval_m15_2.py`, `loc_step_exact_acc` and `err_type_acc` were **only evaluated on `~40–42` items** where static `item["err_step_expected"] > 0` (`loc_eval_cnt = 40/41/42`), ignoring:
1. All `init_ok = False` Pass-1 errors in `arith_multistep`, `coref_wm`, `negation_contrast`, `adversarial_traps`, and `clarification_abstention` (`~115–120` real Pass-1 errors per run), and
2. All `init_ok = True` items (`~38–45` items per run) where false error alarms (`pred_err_step > 0` on valid Pass-1) went unmeasured!

### Bug #2: Extreme `NONE_VALID` Majority Collapse (`macro_f1 = 0.074–0.099`)
Full 200-item causal auditing (`reports/m23-uir/m15_3/stage0_forensic_audit.json`) across all 3 preserved `B4` seeds (`17, 29, 43`, `600` total items) reveals severe head collapse:

| Metric | Seed `17` | Seed `29` | Seed `43` | 3-Seed Mean |
|---|---:|---:|---:|---:|
| Reported Static `step_exact_acc` (`n=40–42`) | `0.2500` | `0.2195` | `0.1905` | `0.2200` |
| Reported Static `type_exact_acc` (`n=40–42`) | `0.1000` | `0.1707` | `0.0714` | `0.1140` |
| **Causal Error-Only `step_exact_acc`** (`n=155–162`) | `0.2911` | `0.2258` | `0.2840` | `0.2670` |
| **Causal Error-Only `step_within1_acc`** | `0.4430` | `0.4581` | `0.4198` | `0.4403` |
| **Causal Error-Only `type_exact_acc`** | `0.0823` | `0.0839` | `0.1173` | `0.0945` |
| **Detection Precision / Recall** (`pred_step > 0`) | `0.8539 / 0.4810` | `0.8316 / 0.5097` | `0.8372 / 0.4444` | `0.8409 / 0.4784` |
| **200Q Error-Type Accuracy** | `0.2450` | `0.2650` | `0.2700` | `0.2600` |
| **200Q Majority-Class Baseline (`NONE_VALID`)** | `0.2100` | `0.2250` | `0.1900` | `0.2083` |
| **200Q Macro-F1 (All 17 Classes)** | **`0.0886`** | **`0.0741`** | **`0.0990`** | **`0.0872`** |
| **200Q Macro-F1 (Present Classes)** | `0.1004` | `0.0840` | `0.1123` | `0.0989` |

**Root Cause (Verified from 17x17 Confusion Matrix)**:
- Across `600` items (`3 seeds x 200`), `loc_type_head` predicted **`NONE_VALID` (class `0`) `465 / 600` times (`77.5%`)** (`156/200`, `154/200`, `155/200`), while **12 of 17 error classes had `0` true positives** (`WRONG_OPERAND_SLOT`, `PERCENT_SCALE_ERROR`, `INTERMEDIATE_RES_REF_ERROR`, `DIVIDE_BY_ZERO_ERROR`, `OOB_REF_OR_INSUFFICIENT_OPS`, `EARLY_STOP_OR_MISSING_STEP`, `UNGROUNDED_ABSTENTION_OR_MISSING_INFO`, etc.).
- Why? (a) ~82% of M15.2 training rows (`6,100` replay + `RETAIN` rollouts) carried `err_step = 0, err_type = 0` with unweighted cross-entropy; (b) `loc_step_head` & `loc_type_head` only saw pooled `[text_ctx, think_vec, obs_feat]`, lacking any per-step token/span representation of steps `s_1 .. s_6`.

---

## 3. Forensic Audit of All `115` `B4` Rollback Triggers (Part 1.3)

Inspecting every single `tool_status == "rollback_to_valid_init"` trace across Seeds `17` (`36`), `29` (`41`), and `43` (`38`) yields **`115` total triggers**:

| Rollback Bucket | Seed 17 | Seed 29 | Seed 43 | 3-Seed Sum | Share |
|---|---:|---:|---:|---:|---:|
| **`1_correctly_prevented_harmful_or_kept_valid`** (`init_ok=True`) | `7` | `4` | `3` | **`14`** | **`12.2%`** |
| **`4_no_distinct_plan_or_wrong_init_preserved`** (`init_ok=False`, `plan_changed=False`, `init_inv=True`) | `29` | `33` | `31` | **`93`** | **`80.9%`** |
| **`5_verification_or_structural_problem`** (`init_ok=False`, exec/invariant mismatch) | `0` | `4` | `4` | **`8`** | **`7.0%`** |
| **`2_wrongly_blocked_valid_repair`** | `0` | `0` | `0` | `0` | `0.0%` |
| **`3_masked_wrong_init`** | `0` | `0` | `0` | `0` | `0.0%` |
| **Total Rollback Triggers** | **36** | **41** | **38** | **115** | **100.0%** |

**Key Finding**: **`101 / 115` (`87.8%`) of `B4` rollback triggers fired on WRONG Pass-1 answers (`init_ok = False`)!**
Why? `eval/run_m15_2_turn` triggered `rollback_to_valid_init` whenever `init_inv["passed"] and init_val is not None and (not post_inv["passed"] or (not plan_changed and init_e5_val is not None))`. Because `init_inv["passed"]` only checked numeric finiteness + coarse regexes, ANY finite wrong Pass-1 answer where Pass-2 repeated the same plan (`not plan_changed`) got stamped as `"rollback_to_valid_init"`.

---

## 4. Direct Design Mandates for M15.3

1. **Step-Aware Causal Localization (`C1`)**: Add `StepAwareCausalLocalizer` (step-span pooling over `1..6` + step-to-question cross-attention + causal step self-attention) + inverse-sqrt class-balanced localization losses so all 17 classes and steps `1..6` are genuinely learned.
2. **Minimal Dependency-Aware Repair (`C2`)**: Feed Pass-2 explicit `[keep] ... [/keep] [broken] ... [/broken] [tail] ... [/tail]` spans, weight repair/descendant tokens (`1.6x`), and **remove Pass-2 training on `RETAIN` items** (eliminating the copy shortcut!).
3. **Real Deterministic Execution & 5–10 Entity Grounding (`C3`)**: Train & evaluate on balanced 3–6 step dependency chains, 5–10 entity tasks (`5–8` grounded slots + multi-turn Working Memory updates), and real runtime tool errors (`OBS_FEAT_DIM_3 = 32`).
4. **Verified-Only Rollback Guard (`C4`)**: Require `init_inv["passed"]`, `init_think_det["ok"]`, no Pass-1 exec errors, AND `init_cot_e5_agree` before allowing rollback to Pass-1 (`should_rollback_to_init_m15_3`), plus dev-calibrated `review_tau`.
