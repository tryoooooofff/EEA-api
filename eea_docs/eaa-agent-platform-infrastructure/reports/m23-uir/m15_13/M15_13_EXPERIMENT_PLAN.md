# M15.13 Controlled Experimentation Plan (CPU-Only)

**Date:** `2026-12-06`  
**Execution Policy:** Strict CPU-only (`CUDA_VISIBLE_DEVICES=""`), small controlled CPU models & diagnostic probes only; zero large-scale formal training; zero M15.11 usage; all original checkpoints (`m14/`, `m13_rel/`, `m15_5/`, `checkpoints/`) remain frozen and unmodified.

---

## 1. Frozen Baselines & Evaluation Splits

| Role | Split / Dataset | Count | Isolation Status |
|---|---|---:|---|
| **Training Only** | `m15_13/data/semantic_training_data.jsonl` | 44 | Disjoint semantic families (`41` unique) |
| **Dev Selection** | `m15_13/data/semantic_dev_data.jsonl` | 22 | Disjoint from train & diagnostic (`20` unique families) |
| **Held-Out Diagnostic** | `m15_13/data/semantic_diagnostic_data.jsonl` | 22 | Disjoint from train & dev (`20` unique families) |
| **External Frozen Eval** | `m15_8_dev_80q_annotations.jsonl` | 80 | Unseen during M15.13 authoring/training |
| **External Frozen Eval** | `m15_8_blind_250q_annotations.jsonl` | 250 | Unseen during M15.13 authoring/training |
| **Contrastive / Paraphrase** | `m15_8_contrastive_pairs.jsonl` (`400` pairs) & `m15_12_paraphrase_contrast_diag.jsonl` (`48` pairs) | 448 | Unseen behavioral probes |

**Frozen Baseline Scores (post-Phase-1 patch verification):**
- `A0_M14_S2_12M_A3_E5`: `m15_8_dev_80q = 0.0875 (7/80)`, `m15_8_blind_250q = 0.0720 (18/250)`.
- `E5_MicroCoT-seed43`: `m15_8_dev_80q = 0.0375 (3/80)`, `m15_8_blind_250q = 0.0240 (6/250)`.
- `M15_5_Deterministic_Runtime`: `m15_8_dev_80q = 0.1125 (9/80)`, `m15_8_blind_250q = 0.1000 (25/250)`, `m15_8_contrastive_pairs = 0.2500`, `m15_12_paraphrase_48 = 0.4583`.
- `M15_5_SymPy_Ledger` (Backward Verifier baseline): M15.12 natural error recall `0.4561` (`FRR = 0.0`), `0.0%–1.0%` detection on `entity_swap`, `sign_direction_reversal`, `operator_substitution`, `condition_branch_inversion`, `variable_role_confusion`.

---

## 2. Controlled CPU Experiments (Modules A–F + Integrated Ablations)

### Experiment A — Module A: Numeric Semantic Typing & Span-Role Classification
- **Frozen Baseline:** `M15_5` lexical numeric extraction (`QUESTION_INDEX` leak `100.0%`, `ENTITY_ID` leak `81.08%`, `DATE_OR_TIME` leak `68.75%`, `DISTRACTOR` leak `61.54%`) and `A0` (`ENTITY_ID` leak `94.59%`).
- **Hypothesis:** A dedicated contextual numeric span classifier (`NumericRoleTagger`, frozen `E5_MicroCoT` context features + bilingual char/token span-window features trained only on `semantic_training_data.jsonl` `n=44`) distinguishing `11` semantic roles (`OPERAND`, `CONSTRAINT_BOUND`, `PERCENTAGE`, `PERCENTAGE_POINT`, `RATE`, `ENTITY_ID`, `DATE_OR_TIME`, `REFERENCE_ID`, `DISTRACTOR`, `HISTORICAL`, `UNIT_FACTOR`) will cut non-operand leak rates on unseen M15.13 dev/diag AND M15.8 `ENTITY_ID`/`DISTRACTOR`/`DATE_OR_TIME` spans below `15%`.
- **Architecture & Hyperparameters:** Compact CPU MLP / multi-head span classifier (`d_in` bilingual contextual + lexical window features -> `128 -> 64 -> 11` classes + binary `is_operand` head), `AdamW(lr=3e-3, wd=1e-2)`, `seed={17,29,43}`, `max_epochs=180`, checkpoint `m15_13/checkpoints/exp_module_a_numeric_role.pt` (weights-only, stripped of optimizer state).
- **Success Criteria:** `>= 0.85` macro-role / binary operand F1 on `dev` + `diagnostic`; `>= 50%` relative reduction in non-operand span leak rate on `m15_8_dev_80q` + `m15_8_blind_250q`.
- **Deliverable:** `reports/m23-uir/m15_13/numeric_role_results.json`.

### Experiment B — Module B: Entity Identity & Multi-Entity Coreference Binding
- **Frozen Baseline:** `M15_5` and `A0` achieve `0/38 (0.0%)` on `m15_8_contrastive_pairs` `entity_binding` and fail multi-entity chains (`"it"`, `"它"`, `"前者"`, `"latter"`, `Node 1 vs Node 2`).
- **Hypothesis:** Explicit entity-mention extraction paired with a learned CPU bilingual span-to-entity & role-binding scorer (`EntityBinderNet`, trained on `semantic_training_data.jsonl`) plus entity-swap invariance checks will resolve cross-sentence pronouns/aliases and track sender/receiver roles cleanly.
- **Architecture & Hyperparameters:** Pairwise bilinear/MLP mention-to-entity & span-to-entity scorer (`hidden=64`, `AdamW(lr=3e-3)`, `seed=43`, `150` epochs), checkpoint `m15_13/checkpoints/exp_module_b_entity_binder.pt`.
- **Success Criteria:** `>= 0.85` entity-binding accuracy on M15.13 `dev`/`diagnostic` multi-entity items, and `>= 0.70` accuracy on M15.8 `entity_binding` contrastive pairs (`40` pairs, vs `0/38` baseline).
- **Deliverable:** `reports/m23-uir/m15_13/entity_binding_results.json`.

### Experiment C — Module C: Operator, Direction, Condition & Paraphrase Semantics
- **Frozen Baseline:** `M15_5` gets `0/40` on `cond_polarity`, `2/34 (5.88%)` on M15.8 conditionals, and fails `"reduced to X%"` vs `"reduced by X%"` and percentage-point changes.
- **Hypothesis:** A bilingual semantic-relation & condition-polarity classifier (`OperatorDirectionNet`, trained on `semantic_training_data.jsonl`) over clause-level EN/ZH cues and span roles will separate operator choice (`ADD/SUB/MUL/DIV/PCT_ADD/PCT_SUB/PCT_TO_TARGET/PCT_PT_ADD/PCT_PT_SUB/...`), argument direction (`A - B` vs `B - A`), and condition polarity (`IF_GT/GE/LT/LE/EQ/NE/UNLESS_*`).
- **Architecture & Hyperparameters:** Multi-head clause/span feature MLP (`hidden=96`, `AdamW(lr=3e-3)`, `seed=43`, `180` epochs), checkpoint `m15_13/checkpoints/exp_module_c_op_dir.pt`.
- **Success Criteria:** `>= 0.85` operator + direction accuracy on `dev`/`diagnostic`; significant gains on M15.8 `cond_polarity` (`0.00` baseline) and `m15_12_paraphrase_contrast_diag.jsonl` (`0.4583` baseline).
- **Deliverable:** `reports/m23-uir/m15_13/operator_semantics_results.json`.

### Experiment D — Module D: Goal Completeness, Supporting Ops & Clarify/Contradiction Detection
- **Frozen Baseline:** `M15_5` suffers `79.71%` goal omission at `3` goals and `79.07%` at `4–8` goals, plus `0/40` on `output_selection` and `0/3` on `GOAL_OVERFLOW`.
- **Hypothesis:** Decomposing intent/goal-count/report-vs-supporting flags and running explicit pre-execution ambiguity/contradiction/missing-info guards (`GoalGraphPlanner`) trained on `semantic_training_data.jsonl` will raise multi-goal completeness and precision on `needs_clarification`.
- **Architecture & Hyperparameters:** `GoalInventoryHead` (`intent`, `goal_count_bucket`, `clarify_reason`, `report_mask`; `hidden=96`, `AdamW(lr=3e-3)`, `160` epochs), checkpoint `m15_13/checkpoints/exp_module_d_goal_planner.pt`.
- **Success Criteria:** `>= 0.85` goal-completeness & clarify accuracy on M15.13 `dev`/`diagnostic`, and `>= 50%` reduction in multi-goal omission on `m15_8_dev_80q` + `m15_8_blind_250q`.
- **Deliverable:** `reports/m23-uir/m15_13/goal_completeness_results.json`.

### Experiment E — Module E: Typed Semantic IR Construction & Independent Text-to-Plan Alignment
- **Frozen Baseline:** No prior module verifies a candidate IR/plan independently against the original prompt before execution (`M15_5` executes unverified slots; `A0` predicts ungrounded answers).
- **Hypothesis:** Building a separate `TextToPlanAligner` (`IndependentTextToPlanCheck`) that checks any candidate `M1513SemanticIR` against original text evidence (entity consistency, operand grounding, operator/direction alignment, condition polarity, reported-goal match, contradiction & unsupported-assumption check) will reject misaligned IRs before execution with low false-rejection on valid IRs.
- **Success Criteria:** `>= 0.90` recall on corrupted IR perturbations (entity swap, operator flip, direction reversal, distractor leak, condition inversion, missing goal, unsupported assumption) with `<= 0.05` false rejection on gold IRs across `dev` + `diagnostic`.
- **Deliverable:** `reports/m23-uir/m15_13/semantic_alignment_results.json`.

### Experiment F — Module F: Independent Backward Verification (F1 Mathematical + F2 Independent Semantic Reconstruction)
- **Frozen Baseline:** `M15_5_SymPy_Ledger` detects `99.4%–100%` of arithmetic/distractor corruptions (`overall recall = 0.4561`) yet `0.0%–1.0%` of semantic corruptions (`entity_swap`, `sign_direction_reversal`, `operator_substitution`, `condition_branch_inversion`, `variable_role_confusion`).
- **Hypothesis:** Combining **F1** (exact SymPy equation/unit/bounds/reversibility verification) with **F2** (independent semantic reconstruction straight from raw text that compares independently reconstructed entities, relations, operators, directions, condition polarity, and goals against the candidate IR without trusting the candidate IR) will lift total semantic-corruption recall from `0.0%–1.0%` to `>= 0.85` while keeping false rejection `<= 0.05`.
- **Success Criteria:** Evaluate F1-only vs F2-only vs F1+F2 across ALL 10 natural + semantic corruption families on `m15_8_dev_80q + m15_8_blind_250q` (`330` items) and M15.13 `dev` + `diagnostic` (`44` items).
- **Deliverable:** `reports/m23-uir/m15_13/backward_verification_results.json`.

### Experiment G — Integrated End-to-End Ablation Evaluation
- **Systems Compared (Strictly Disjoint from Oracle Diagnostics):**
  1. `A0_M14_S2_12M_A3_E5` (frozen neural baseline)
  2. `E5_MicroCoT-seed43` (frozen neural CoT baseline)
  3. `M15_5_Deterministic_Runtime` (frozen rule baseline)
  4. `+A (Numeric Typing Only)`
  5. `+A+B (+Entity Binding)`
  6. `+A+B+C (+Operator & Condition Semantics)`
  7. `+A+B+C+D (+Goal Completeness & Clarify)`
  8. `+A+B+C+D+E (+Independent Text-to-Plan Alignment)`
  9. `+A+B+C+D+E+F (Full M15.13 Pipeline w/ F1+F2 Backward Verification & Safe Revision)`
  10. Separate section: `ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT` (Oracle IR -> SymPy / M15.8 Executor).
- **Evaluation Sets:** M15.13 `dev` (`22`), M15.13 `diagnostic` (`22`), `m15_8_dev_80q` (`80`), `m15_8_blind_250q` (`250`), `m15_8_contrastive_pairs` (`400` pairs), `m15_12_paraphrase_contrast_diag` (`48` pairs).
- **Deliverable:** `reports/m23-uir/m15_13/integrated_evaluation_results.json`.
