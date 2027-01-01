# M15.14 Research Proposal — Neural-Symbolic Semantic IR Generation & Multi-Goal Backward Reconstruction

**Based Strictly on M15.13 Empirical Findings (`2026-12-06`)**

---

## 1. Empirical Diagnosis from M15.13

M15.13 proved both sides of the semantic bottleneck with controlled experiments:
1. **Individual Semantic Modules Work Strongly**:
   - **Module A** reduced unseen M15.8 non-operand span leak from **`64.49%` (`M15_5`) -> `20.87%`**, eliminating `QUESTION_INDEX` (`100% -> 0%`) and `INSTRUCTION_INDEX` (`16.7% -> 0%`) leaks and achieving **`97.06%`** role accuracy on M15.13 `dev` (`90.00%` `diagnostic`).
   - **Module B** lifted M15.8 `entity_binding` contrastive pair accuracy from **`0.00` (`0/100`) -> `1.00` (`100/100`)** target selection (`0.66` standalone, **`1.00`** integrated).
   - **Module C** lifted M15.8 `cond_polarity` detection from **`0.00` (`0/100`) -> `1.00` (`100/100`)** (`0.67` standalone execution).
   - **Module D** reduced 3+ goal omission on 112 M15.8 items from **`79.46%` -> `25.89%`** and achieved **`100%`** clarify precision/recall on M15.13 `dev`/`diagnostic`.
   - **Module E+F** lifted 12-category corruption detection on 330 M15.8 items from **`55.57%` -> `71.75%`** (`condition_branch_inversion: 0% -> 97.1%`, `variable_role_confusion: 0% -> 100%`, `sign_direction_reversal: 0.7% -> 59.1%`, `entity_swap: 0% -> 22.4%`).
2. **Remaining Bottlenecks Exposed Honestly by M15.13**:
   - **Gap 1 — Complex Multi-Clause & Inline-Expression Plan Composition**: Integrated `M15_13_Full_ABCDEF` reached **`50.00%`** (`dev`) and **`72.73%`** (`diagnostic`), and **`58.75%`** (`m15_8_contrastive_400`, vs `25.00%` `M15_5`), yet only **`18.75%`** (`dev_80q`) and **`15.20%`** (`blind_250q`). Why? M15.8 items combine inline arithmetic (`Batch 1 has 12*4 items, Batch 2 has 100-28...`), 4–8 nested dependencies, and Chinese `分别`/`同时` multi-branch clauses that exceed a lightweight deterministic clause composer trained on 44 examples.
   - **Gap 2 — Multi-Clause F2 Reconstruction Recall & FRR**: On multi-goal M15.8 corruptions, F1+F2 still missed `77.6%` of `entity_swap`, `72.4%` of `operator_substitution`, `80.7%` of `wrong_dependency_reference`, and `66.7%` of `unit_mismatch`, with `8.56%` clean false rejection (`0.0%` on M15.13 `dev+diag`).
   - **Gap 3 — Contextual Distractors (`DISTRACTOR` leak = `35.0%`) & `seq_vs_indep` Regression (`1.00 -> 0.67`)**: Purely local span windows cannot distinguish `"shipping 20 yuan"` when omitted from the final question without clause-level goal-scope binding.

---

## 2. Proposed M15.14 Research & Architecture Agenda

### Track 1 — Expand Bilingual Semantic IR Corpus (`44 -> 600+` Multi-Goal Scenarios, Zero Template Clones)
- Author `600+` diverse EN/ZH/mixed scenarios covering 3–8 goal DAGs, inline compound arithmetic (`12*4`), multi-entity comparative chains, unit-conversion chains (`min/hr`, `km/m`, `USD/EUR` with explicit rates), and hard contextual distractors, preserving strict semantic-family split isolation.

### Track 2 — Neural Sequence-to-Semantic-IR Pointer-Generator (Using Existing `E5` / `S2` Representations)
- Replace deterministic clause assembly in `build_candidate_semantic_ir` with a compact **pointer-over-`@num_i` Semantic IR Decoder** initialized from `E5_CorefCombined` / `S2-12M` + Module A/B typed span embeddings:
  - Pointer attention directly over typed `@num_0..@num_k` and `@res_1..@res_m` slots guarantees grounded operand binding (`0` hallucinated numbers).
  - Multi-task heads predict `op`, `direction`, `cond_type`, `report_to_user`, and `clarify_reason` jointly per goal step.
- *(Only execute formal multi-seed neural training once GPU/TPU accelerator phase is explicitly authorized; verify CPU prototype convergence first on `n<=120` items.)*

### Track 3 — Clause-Aligned F2 Backward Reconstructor & Repair Loop
- Upgrade F2 from global keyword heuristics to **clause-aligned semantic tree comparison**:
  - Align each candidate goal `g_i` to its supporting text clause span (`evidence_span`),
  - Re-verify `op`, `arg_order`, `entity_id`, and `@res_k` dependency per clause (targeting `>= 0.85` detection on `entity_swap`, `operator_substitution`, and `wrong_dependency_reference` with `< 0.03` clean FRR),
  - Feed structured F2 error diagnostics back into the pointer-IR decoder for **1-step constrained re-decoding** (instead of heuristic string patching).

### Track 4 — Recovery of Lost M15.10 / M15.11 Benchmarks & Automated Snapshot Guard
- Keep repo patchset strictly under `100 MB` via automated pre-commit/end-of-turn footprint checks (`m15_13_artifact_manager.py`) and `.pt.xz` archival for superseded checkpoints.
- Do not mix M15.11 `190q` with M15.14 training; if recovered from external archive, keep it strictly isolated as final blind evaluation.

---

## 3. Concrete M15.14 Acceptance Gates

| Metric | M15.13 Baseline | M15.14 Target |
|---|---:|---:|
| M15.13 `diagnostic` Exact Accuracy | `0.7273` | `>= 0.88` |
| `m15_8_dev_80q` / `blind_250q` Exact Accuracy | `0.1875 / 0.1520` | `>= 0.65 / >= 0.60` |
| `m15_8_contrastive_400` (`both` acc) | `0.5875` (`seq_vs_indep=0.67`) | `>= 0.85` (zero regression vs `M15_5` on `seq_vs_indep`) |
| `m15_12_paraphrase_48` | `0.3125` | `>= 0.75` |
| F1+F2 12-Corruption Recall / Clean FRR | `0.7175 / 0.0856` | `>= 0.90 / <= 0.03` |
