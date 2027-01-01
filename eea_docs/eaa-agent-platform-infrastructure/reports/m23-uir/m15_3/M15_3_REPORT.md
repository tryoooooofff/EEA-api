# M15.3 Comprehensive Report — Step-Aware Causal Error Localization & Minimal Dependency-Aware Repair

**Date**: 2026-12-03  
**Workspace Scope**: Strictly isolated in `training/nla/m23-uir/m15_3/` and `reports/m23-uir/m15_3/` (`m14`, `m15`, `m15_1`, `m15_2` files and reports remain untouched).  
**Primary Deliverable**: `M15_3_C4` (`3,976,472` parameters; `3` seeds `17, 29, 43`, initialized from `M15_2_B4` and trained on `m15_3_train_trajectories.jsonl` + real Pass-1 rollouts + historical replay).

---

## 1. Executive Summary

M15.3 resolves the core localization, rollback, and repair bottlenecks uncovered by our forensic audit of M15.2:

1. **End-to-End Accuracy & Correction Gain on `m15_3_unseen_200q.jsonl` (`3` seeds)**:
   - **`M15_3_C4` (Full)** achieves **`0.3767 ± 0.0189 -> 0.4267 ± 0.0284` (`+0.0500 ± 0.0132` net correction delta)**, vs `M15_2_B4` **`0.1267 -> 0.0750 (-0.0517)`** (**`+0.3517` higher final accuracy**) and `B0_A4` **`0.1217 -> 0.1217 (+0.0000)`**.
   - **False Reversal Rate** drops from `0.4096 ± 0.0447` (`M15_2_B4`) to **`0.0227 ± 0.0170`**, with **`11.67`** Wrong-to-Right recoveries per 200 questions (vs `0` for `B0_A4` and `M15_2_B4`).
2. **Causal Step Localization & 17-Class Error Attribution**:
   - **Dynamic E2E** (on the model's own Pass-1 errors): `loc_step_exact` **`0.3742 ± 0.0913`** (`0.456` seed 43) vs `0.1067` (`M15_2_B4`), and **17-class Macro-F1** **`0.3059 ± 0.0366`** vs `0.0080` (**38.2x higher**).
   - **Diagnostic Localization & Minimal Repair** (`Diag-Repair` on `m15_3_unseen_200q`): `loc_step_exact` **`0.5018 ± 0.0546`** (vs `0.0213`, **23.6x**), **17-class Macro-F1** **`0.8039 ± 0.0205`** (vs `0.0068`, **118x**, with **all 17/17 error classes positive** and `8/17` at `1.000` on seed 43), **prefix preservation `0.8952`**, **minimal edit efficiency `0.7976`**, and **repaired answer accuracy `0.3889`** (vs `0.1130`).
3. **Verified-Only Rollback Guard & Execution Feedback Recovery**:
   - Rollback precision improves from `0.0741` (`M15_2_B4`, where `87.8%` of rollbacks preserved wrong Pass-1 plans) to **`1.0000 ± 0.0000`** across all 3 seeds of `C4`.
   - `exec_feedback_recovery` reaches **`0.7167 ± 0.1528`** (`0.850` seed 17) vs `0.1250` (`M15_2_B4`); `entities >= 5` reaches **`0.2696 ± 0.0339`** vs `0.0245` (**11.0x**).

---

## 2. M15.2 Forensic Root Causes & How M15.3 Fixed Each

See `M15_3_M15_2_FORENSIC_AUDIT.md` (with `stage0_forensic_audit.json` and reproduced 3-seed baselines):

| M15.2 Failure Mode | Forensic Evidence (Stage 0) | M15.3 Fix |
|---|---|---|
| **Static-only localization & `NONE_VALID` collapse** | `465/600` predictions (`77.5%`) collapsed to `NONE_VALID`; `12/17` error classes had `0` TP (`macro_f1 = 0.074–0.099`) | `StepAwareCausalLocalizer` (per-step tokens cross-attended to question + 32-d obs) + sqrt inverse-frequency class weights |
| **Faulty Rollback Guard** | `101/115 (87.8%)` rollbacks fired on `init_ok=False` because `_extract_e5_answer` returned `"answered"` | `should_rollback_to_init_m15_3` rolls back **only** when Pass-1 passed invariants & execution (`init_val` non-null and no exec errors) |
| **Pass-2 `RETAIN` copy shortcut** | Pass-2 loss computed on `RETAIN` taught Pass-2 to copy Pass-1 unchanged | Pass-2 masked strictly to `is_repair == True`, conditioned on `[keep]/[broken]/[tail]` dependency spans & `1.6x` edited-step token weighting |
| **Overfitted synthetic repair templates** | `220` repeated `type_A_div_zero`/`type_D_wm_stale` items caused `add <num_1> <num_4>` collapse | Diverse `3560`-item trajectory dataset (`16` error classes × `200` + `360` `NONE_VALID`) + `800` real Pass-1 rollouts (`200`-item unseen split, `0` leaks) |
| **`think_vec1` train/eval mismatch** | `train_m15_2` extracted `think_vec1` over gold CoT instead of candidate Pass-1 plan | `train_m15_3` encodes `[think] init_plan [/think]` separately for `think_vec1` |

---

## 3. Architecture, Training & Dataset Validation

- **Architecture & Training (`M15_3_ARCHITECTURE_AND_TRAINING.md`)**: `M15_3MicroCoTModel` (`3,976,472` params) preserves `M15RelBiAttnModel` (`e5`) and adds `StepAwareCausalLocalizer`, `OBS_FEAT_DIM_3 = 32` (appending 8 deterministic execution & dependency features), `+8` structural/dependency tokens (`<err_s7>`, `<err_none>`, `[keep]`, `[broken]`, `[tail]`, `<fb_div0>`, `<fb_oob>`, `<fb_prob>`), and extended `M15_3WorkingMemoryState` (supporting `4th`–`10th` ordinals and `"the Nth number"` references).
- **Datasets & Validator (`M15_3_DATASET_AND_VALIDATOR_AUDIT.md`)**:
  - `m15_3_train_trajectories.jsonl`: `3,560 / 3,560` valid (`0` invalid, `754` `entities>=5`, `1,272` `steps>=3`).
  - `m15_3_dev.jsonl`: `356 / 356` valid (`0` invalid, used exclusively for dev validation & `review_tau` calibration).
  - `m15_3_unseen_200q.jsonl` (SHA-256 `3c6517481fb25bd6c0fd6a4f891a5df9b943a2e58f6763c6d7b0d3c9828dd8d2`): `200 / 200` valid, `0` train/dev leaks, covering all `17/17` error types, `131` multi-step (`>=3`), `68` `entities>=5`, `40` execution-feedback, and `20` retention/clarification items.
  - **Pilot Gate (`C4_pilot`, 1 epoch on `m15_3_dev.jsonl`)**: `diag_step_exact = 0.9125`, `diag_macro_f1 = 0.8887`, `e2e_final = 0.5562`, `rep_ans = 0.7524` (passed before full runs).

---

## 4. Results, Ablations, & White-Box Trace Findings

Full tables appear in `M15_3_RESULTS_AND_ABLATIONS.md` and `M15_3_TRACE_INSPECTION.md`. Key highlights:

- **Controlled Ablations (`Seed 43`)**: `C1` (`+StepAwareCausalLocalizer + Class-Balanced`) unlocks error localization (`diag_macro_f1` `0.007 -> 0.733`, E2E `0.120 -> 0.415`); `C2` (`+Minimal Repair`) improves `diag_loc` (`0.452 -> 0.543`); `C3` (`+Real Exec FB + 800 Rollouts`) lifts E2E error-type F1 (`0.224 -> 0.329`); `C4` (`+Verified Rollback Guard + Dev-Calib tau=0.35`) drives Rollback Precision to `1.000`, `W->R` from `1 -> 11`, and E2E `delta` to `+0.040` (`+0.050` across 3 seeds).
- **White-Box Trace Inspection (`M15_3_C4-seed43__m15_3_200q.jsonl`, `N=200`)**:
  - `1_loc_step_success`: `72` | `2_loc_step_failure`: `86` | `3_minimal_repair_success`: `14` | `4_minimal_repair_failure`: `118` | `5_exec_recovery_success`: `22` | `6_exec_recovery_failure`: `19` | `7_retain_valid_kept`: `68` | `8_false_reversal_or_rollback`: `3`.
  - **Primary remaining bottleneck**: In many `4_minimal_repair_failure` and `6_exec_recovery_failure` cases (e.g., `m15_3_u200_011`, `m15_3_u200_096`), `StepAwareCausalLocalizer` accurately localized BOTH the earliest failing step and exact error type (`pred_step == causal_step`, `pred_type == causal_type`), yet greedy Pass-2 decoding emitted `pass2_unchanged_plan` because the `[keep]/[broken]/[tail]` prompt included the original plan text and greedy decoding defaulted to copying it on unfamiliar multi-step templates.
- **Non-Regression**: `m15_2_200q` (`0.2050` vs `0.2067`), `m15_1_200q` (`0.1917` vs `0.1533`), `pt3_dev` (`1.000`), `pt4_dev` (`1.000`), `m15_unseen_40q` (`0.675` vs `0.625`), `phase5_60q` (`85.0%`), `studio_4q` (`4/4`), `coref_swap_10q` (`10/10`), and `diag8` (`8/8`) all held parity or improved. `bench_b` (`24/30` vs `29/30`) and `unseen_60q` (`0.7833` vs `0.8333`) dipped modestly because `train_m15_3` omitted E5 step-by-step `op_loss` replay; `WorkingMemoryState` preserved `100%` of entity slots on 5–7 entity dialogues (`wm_state_preservation_rate = 1.000`), though end-to-end 6–8 entity multi-turn arithmetic remains limited by 4-step Micro-CoT length (`wm_multiturn_ge5_ans_acc = 0.000`).

---

## 5. Limitations & Next Steps

1. **Pass-2 Unchanged-Plan Copying (`pass2_unchanged_plan`)**: Add candidate-diverse Pass-2 beam search (rejecting `final_plan == init_plan` when `review_action in {REVISE_PLAN, EXEC_RECOVER}` and `init_inv` failed) or symbolic step-patch decoding targeted directly at `pred_err_step`.
2. **E5 `op_loss` Replay**: Include a lightweight `0.35 * e5_op_loss` replay term in `train_m15_3.py` to keep `bench_b` at `29/30` and `unseen_60q` at `83–87%`.
3. **5+ Step Multi-Entity Chaining**: Extend Micro-CoT generation budget and multi-operand `add <num_0> ... <num_k>` training coverage for 5–10 entity multi-turn queries.

---

## 6. Artifact & Verification Index

- **Reports (`reports/m23-uir/m15_3/`)**:
  - `M15_3_REPORT.md` (this report)
  - `M15_3_M15_2_FORENSIC_AUDIT.md` & `stage0_forensic_audit.json`
  - `M15_3_ARCHITECTURE_AND_TRAINING.md`
  - `M15_3_DATASET_AND_VALIDATOR_AUDIT.md` & `m15_3_unseen_200q_sha256.json`
  - `M15_3_RESULTS_AND_ABLATIONS.md`
  - `M15_3_TRACE_INSPECTION.md` & `trace_inspection_summary.json`
  - `summary_metrics.json` & `checkpoint_manifest.json`
  - `eval_{B0_A4,M15_2_B4,C4}_seed{17,29,43}.json`, `eval_C{1,2,3}_seed43.json`, `eval_C4_pilot_dev.json`, `traces/*.jsonl`
- **Code & Checkpoints (`training/nla/m23-uir/m15_3/`)**:
  - Modules: `m15_3_{taxonomy,repair_graph,working_memory,tools,tokenizer,model,validator,data,build_unseen_200q,smoke_test,inspect_traces}.py`, `train_m15_3.py`, `eval_m15_3.py`, `stage0_audit_m15_3.py`, `reproduce_m15_2_baselines.py`, `run_m15_3_suite.py`
  - Checkpoints (`checkpoints/`): `M15_3_C{1,2,3}-seed43.pt`, `M15_3_C4-seed{17,29,43}.pt`, `M15_3_C4_pilot-seed43.pt`, plus reproduced baselines in `checkpoints/baselines/`.
