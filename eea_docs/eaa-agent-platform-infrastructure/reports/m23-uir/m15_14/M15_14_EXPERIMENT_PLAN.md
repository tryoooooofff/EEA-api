# M15.14 Phase 6 — Controlled Experiment Plan (Two Evidence-Supported Directions)

**Date:** `2026-12-06`  
**Strict Compute & Leakage Rules:** CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero access to `m15_14_heldout_80q.jsonl` (`SHA-256: 9cd76965...`), zero training on M15.8 / M15.11 / M15.12 / `dev_40q` labels, and all frozen M15.13 checkpoints preserved untouched.

---

## Frozen Baseline Under Comparison
- **M15.5 Deterministic Runtime** (`m15_5_runtime.py`)
- **M15.13 `Full_ABCDEF`** (reproduced unmodified in Phase 2)

---

## Experiment 1 — `Exp1_Dependency_Cond_Output_Integration` (Targeted CPU Training + Structural IR Composition)

1. **Evidence Motivation (Phases 2–3):**
   - `seq_vs_indep` regressed `100% -> 67%` exclusively due to `mixed` 2-clause independent prompts collapsing to `single_goal` (`33/33` regressions).
   - `cond_polarity` lost `66/100` sides because `build_candidate_semantic_ir` failed to split Chinese comma `，` in conditional prompts (`计算 40+8，若大于 53 则加 16`), triggering empty-plan `CLARIFY(MISSING_INFO)`, and `OperatorAndConditionNet` misclassified short Chinese `"加 17"` tails (`33` sides).
   - `output_selection` lost `66/100` sides due to missed `"并输出"` / `"（output）"` markers in Module D.
   - `13/17` `Blind250` regressions occurred when multi-clause prompts had `>=2` operands in clause 2 and were dropped by sequential chaining.
2. **Hypothesis:**
   - Retraining **Module C (`OperatorAndConditionNet_M14`)** and **Module D (`GoalIntentAndClarifyNet_M14`)** (same compact architecture, separate checkpoints under `m15_14/checkpoints/`) on `44` M15.13 train items + `24` independently authored M15.14 bilingual training items (`m15_14_train_24q.jsonl`, strictly disjoint families) PLUS structural clause-arity composition (`len(cl_spans) >= 2` without `@res` anaphor -> parallel branch, Chinese comma `，` conditional split, multi-goal series handling) will recover `seq_vs_indep` near `1.00`, lift `cond_polarity` and `output_selection` substantially, and raise `m15_14_dev_40q` and `m15_8_dev_80q` without breaking `entity_binding = 1.00`.
3. **Expected Measurable Change (on Development Data):**
   - `m15_8_contrastive_400`: `0.5875 -> >= 0.85` (`seq_vs_indep: 0.67 -> >= 0.95`, `cond_polarity: 0.34 -> >= 0.80`, `output_selection: 0.34 -> >= 0.80`, `entity_binding: 1.00` retained).
   - `m15_14_dev_40q`: `0.4250 (17/40) -> >= 0.70`, with net positive gain and lower regression rate vs `M15_5`.

---

## Experiment 2 — `Exp2_F1_F2_Localized_Repair_And_Retention_Gate` (Fixing F-to-Repair Wiring & Safe Verification)

1. **Evidence Motivation (Phases 1 & 5):**
   - `run_full_abcdef` passed stale `al["issues"]` instead of `ver["f1_issues"] + ver["f2_issues"]` into `_attempt_safe_ir_repair`, yielding `0` F-driven repairs across all datasets.
   - Replacing `M15_5` unconditionally with `build_candidate_semantic_ir` damaged `17` `Blind250` and `3` `Dev22` prompts that `M15_5` solved cleanly.
2. **Hypothesis:**
   - Wiring `F1 + F2_M14` diagnostics directly into a localized semantic repair function (handling missing output `report_to_user`, condition polarity mismatch, entity target swap, extra dependency edge on independent clauses, and passive subtraction order) PLUS a safe verification retention gate (`_safe_m155_fallback_when_ir_incomplete`) will convert `Exp1` + `E/F` into positive net repair gain with minimal regressions on `M15_5` successes.
3. **Expected Measurable Change (on Development Data):**
   - `ABCDEF_M14_Exp2` outperforms both `M15_5`, `M15_13_Full_ABCDEF`, and `Exp1_No_EF` on `m15_14_dev_40q` and `m15_8_dev_80q`, with `regressions <= 2` on `m15_14_dev_40q` and `E/F` net repair gain `> 0`.

---

## Freezing Criterion Before Phase 7
- Evaluate `M15_5`, `M15_13_Full_ABCDEF`, `Exp1 (ABCD_M14)`, and `Exp2 (ABCDEF_M14)` on `m15_14_dev_40q` and `m15_8` dev diagnostics.
- Select and **freeze** the best candidate configuration (`M15_14_Candidate`) BEFORE opening `m15_14_heldout_80q.jsonl` once in Phase 7.
