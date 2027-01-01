# NLA M15.13 Research Proposal — Grounded Clause-to-Semantic-IR Parsing, Contrastive Binding & Semantic Backward Reconstruction

**Based Directly On**: `M15.12` Empirical Bottleneck Evidence (`reports/m23-uir/m15_12/`)

---

## 1. Core Diagnosis from M15.12 That Dictates M15.13

M15.12 established three decisive empirical facts across `330` gold-annotated multi-goal bilingual problems (`m15_8_dev_80q` + `m15_8_blind_250q`), `400` minimal semantic contrast pairs (`800` questions), and `12` controlled corruption classes:

1. **Symbolic equation solving is NOT a bottleneck (`Condition D = 330/330 = 100.00%`)**, and the deterministic executor is `99.09%` (`327/330`, only 3 `GOAL_OVERFLOW` status-mapping bugs).
2. **Goal segmentation + distractor stripping ALONE yields only `+6.06 pp` (`10.30% -> 16.36%`), whereas full semantic IR binding jumps `+82.73 pp` (`16.36% -> 99.09%`)**. Thus the **#1 bottleneck (`>80 pp`)** is **clause-level semantic representation & variable/operator/entity/condition binding**:
   - `missing_goal`: `31.1%` (`92/296` M15.5 failures), `47.2%` (`144/305` A0 failures)
   - `numeric_role_confusion` (distractor/ID/time leak): `72–83%` leak rate on non-value numbers (`nonvalue_num_clean_rate = 0.1724–0.2778`)
   - `operator_acc`: `27.7%–28.1%`
   - `equation_semantic_acc`: `7.58%` (A0) / `10.61%` (M15.5) despite `62.4%–97.3%` syntactic solvability
   - `entity_binding` & `cond_polarity` minimal contrasts: `0.0%` pair accuracy on both `A0` and `M15_5`!
3. **Self-consistency / arithmetic backward verification is blind to semantic misinterpretation**:
   - `SymPy_Backward_Constraint_Verifier` catches `99.4%–100.0%` of `missing_output_drop`, `extra_hallucinated_output`, `distractor_number_substitution`, `arithmetic_perturbation`, and `incomplete_constraint_satisfaction`,
   - yet catches **`0.0%–1.0%`** of `entity_swap`, `sign_direction_reversal`, `operator_substitution`, `condition_branch_inversion`, and `variable_role_confusion` until semantic text-to-plan alignment is verified (`99.4%–100.0%`).

---

## 2. M15.13 Concrete Architecture & Training Interventions (Ranked by Measured Impact)

### Priority 1 — Separate Clause-Level Semantic Grounder -> Canonical Equation Graph (Targeting `+82.7 pp` Semantic IR Gap)
- **Do NOT predict raw scalar answers end-to-end or rely on brittle regex clause rules.**
- Train a **clause-aligned neural semantic IR parser** that takes `(question, lexically-scanned numeric spans [s_0..s_k], tracked entity spans [e_0..e_m])` and predicts **typed semantic factors** per clause:
  1. **Span Role Classifier** over `{NUMERIC_VALUE, UNIT_VALUE, PERCENTAGE, RATIO_COMPONENT, ENTITY_ID, DATE_OR_TIME, DISTRACTOR}` (trained with contrastive span-swapping loss to eliminate the `72–83%` distractor/ID leak).
  2. **Entity-Span Pointer & Argument Slot Binder** (`arg1`, `arg2`, `arg3`, `cond_lhs`, `cond_rhs` pointing to `@num_i`, `@res_k`, or `@const_c` via cross-attention over token spans rather than pooled `[CLS]` vectors — directly fixing the pooled representation collapse observed in `S2-12M`).
  3. **Operator & Condition Guard Head** (`op`, `cond_type`, `report_to_user`, `clarify_reason`) with explicit contrast supervision on minimal pairs (`A - B` vs `B - A`, `> vs <`, `more than` vs `times as many as`, active vs passive voice).
- **Execution**: Hand the predicted structured semantic IR directly to a **SymPy / strict deterministic solver** (fixing the 3-line `GOAL_OVERFLOW` -> `needs_clarification` status mapping in `m15_8_schema.py`), guaranteeing `100%` arithmetic soundness once the IR is right.

### Priority 2 — Contrastive & Paraphrase-Invariant Training Objective (Fixing `0%` Pair Accuracy on Entity/Condition/Output Contrasts)
- Require every training mini-batch to pair:
  - **Meaning-preserving paraphrases** (active/passive, clause reordering, EN/ZH cross-lingual, synonym swaps) with a **semantic IR consistency loss** (KL/contrastive alignment of predicted `op`, `arg` entity roles, and `report_to_user`!), directly addressing `37.5%–45.8%` paraphrase invariance.
  - **Minimal semantic contrasts** (from `m15_8_contrastive_pairs` + active/passive + `more than`/`times` + `> / <`) with a **hard margin loss** requiring distinct IR slots when a single operator, direction, entity, or condition polarity flips.

### Priority 3 — Text-Grounded Semantic Backward Reconstruction (Fixing `0–1%` Semantic Error Detection in Verifier)
- Replace `M15_5`'s regex-gated backward check (`1.35%` natural error recall, `5.50%` clean false rejection) and feature-only `DualModeControlHead` (`17.65%` FRR) with a **two-stage verifier**:
  1. **SymPy Structural & Domain Constraint Gate** (`0.0%` clean FRR, `100%` on output count / arithmetic residual / distractor leak / domain & unit constraints).
  2. **Independent Text-to-Semantic Re-derivation Check**: Given candidate `(plan_IR, outputs)`, reconstruct an independent natural-language back-translation / clause-level entailment check (`Does clause c entail op(arg1, arg2) with entity_ref=e?`), triggering targeted revision **only** on mismatched clauses (`REVISE_TARGETED`) rather than regenerating from scratch.

### Priority 4 — Checkpoint Persistence & Snapshot Size Hygiene
- **Infrastructure Lesson from M15.12**: The loss of `m15_10/` and `m15_11/` occurred because cumulative workspace artifacts hit `129.13 MB > ~128 MB` turn-end patchset cap.
- In M15.13:
  - Keep frozen evaluation checkpoints compact (`fp16` / `.pt.xz` `< 15 MB` per experiment) or publish checkpoints via release/artifact storage tracked by SHA-256 rather than accumulating >100 MB of redundant training dumps inside the repo patchset.
  - Restore or regenerate the `190`-question `M15.11` evaluation benchmark + `M15.10 H4` checkpoint first (`Phase 0`) before comparing M15.13 checkpoints on the exact same frozen benchmark.

---

## 3. Proposed M15.13 Milestones & Falsifiable Acceptance Gates

1. **M15.13-Stage 0**: Recover/re-establish frozen benchmark (`M15.11` 190q + `m15_8_blind_250q`), fix `m15_8_schema.py` `GOAL_OVERFLOW` status (`327/330 -> 330/330`), and fix `m15_8_eval.py` `final_result` adapter key.
2. **M15.13-Stage 1**: Train Clause-Level Span-Pointer Semantic IR Model (CPU/GPU-budgeted, contrast + paraphrase loss) targeting:
   - `nonvalue_num_clean_rate >= 0.90` (up from `0.17–0.28`)
   - `equation_semantic_acc >= 0.65` (up from `0.076–0.106`)
   - `m15_8_contrastive_pairs` pair-both-correct `>= 0.70` (up from `0.088–0.250`)
3. **M15.13-Stage 2**: Integrate SymPy Constraint Gate + Clause-Entailment Backward Verifier targeting:
   - Natural error detection `F1 >= 0.80` (up from `0.027` Native / `0.627` SymPy-Ledger) with `clean FRR <= 0.01`
   - Positive `Thinking` net revision gain (`net_gain > 0`, `retention >= 0.99`).
