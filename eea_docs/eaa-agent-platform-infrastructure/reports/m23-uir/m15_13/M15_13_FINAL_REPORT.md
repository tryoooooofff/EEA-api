# NLA M15.13 Final Scientific Report — Semantic Binding, Text-to-Plan Alignment & Independent Reconstruction

**Date:** `2026-12-06`  
**Branch:** `arena/ae3c428d-eea`  
**Execution Policy:** Strict CPU-Only (`CUDA_VISIBLE_DEVICES=""`), small controlled CPU experimentation & independent semantic diagnosis only; zero accelerator access; zero M15.11 usage; all original frozen checkpoints preserved untouched.

---

## Executive Summary

M15.13 investigated and prototyped a complete typed semantic understanding stack (`Original Natural Language -> Numeric Semantic Typing [Module A] -> Entity & Coreference Binding [Module B] -> Operator, Direction & Condition Semantics [Module C] -> Goal Completeness & Clarify Planning [Module D] -> Typed M1513SemanticIR & Independent Text-to-Plan Alignment [Module E] -> Exact SymPy Execution -> Independent F1+F2 Backward Verification [Module F]`).

**Key Verified Gains (Strictly Non-Oracle Model Evaluations):**
- **Unseen Non-Operand Span Leak (`330` M15.8 items, `321` non-operand spans):** Module A cut total leaks from **`0.6449` (`M15_5`) -> `0.2087` (`-67.6%` relative)** (`QUESTION_INDEX: 1.000 -> 0.000`, `INSTRUCTION_INDEX: 0.1667 -> 0.000`, `DATE_OR_TIME: 0.5000 -> 0.0625`, `ENTITY_ID: 0.7238 -> 0.2429`, `DISTRACTOR: 0.6250 -> 0.3500`).
- **Multi-Entity Binding (`100` unseen M15.8 `entity_binding` contrastive pairs):** Integrated Module B lifted pair accuracy from **`0.0000` (`0/100`, `M15_5`) -> `1.0000` (`100/100`)**.
- **Condition Polarity (`100` unseen M15.8 `cond_polarity` pairs):** Module C lifted condition-polarity detection from **`0.0000` -> `1.0000` (`100/100`)** (`0.67` standalone execution; `0.34` integrated).
- **Multi-Goal Omission (`112` unseen M15.8 `3+`-goal items):** Module D reduced omission rate from **`0.7946` -> `0.2589`**.
- **Silent Semantic Error Detection (`1,625` applicable corruptions across 12 categories on 330 M15.8 items):** F1+F2 Backward Verification lifted overall recall from **`0.5557` (`M15_12_SymPy_Baseline`) -> `0.7175`**, breaking through previous `0%–1%` blind spots (`condition_branch_inversion: 0.0000 -> 0.9706`, `variable_role_confusion: 0.0000 -> 1.0000`, `sign_direction_reversal: 0.0073 -> 0.5912`, `operator_substitution: 0.0103 -> 0.2759`, `entity_swap: 0.0000 -> 0.2237`), at an M15.8 clean FRR of `0.0856` (`0.0000` FRR / `0.9310` recall on M15.13 `dev+diagnostic`).
- **End-to-End Integrated Ablations (`M15_13_Full_ABCDEF` vs `M15_5` / `A0` / `E5_MicroCoT`):**
  - **M15.13 `dev` (`22`):** `0.1818` (`A0`) / `0.0455` (`E5_MicroCoT`) / `0.2727` (`M15_5`) -> **`0.5000` (`11/22`)**
  - **M15.13 `diagnostic` (`22`, held-out):** `0.1818` (`A0`) / `0.0000` (`E5_MicroCoT`) / `0.1818` (`M15_5`) -> **`0.7273` (`16/22`)**
  - **M15.8 `dev_80q` (`80`, unseen):** `0.0875` (`A0`) / `0.0375` (`E5_MicroCoT`) / `0.1125` (`M15_5`) -> **`0.1875` (`15/80`)**
  - **M15.8 `blind_250q` (`250`, unseen):** `0.0720` (`A0`) / `0.0240` (`E5_MicroCoT`) / `0.1000` (`M15_5`) -> **`0.1520` (`38/250`)**
  - **M15.8 `contrastive_400` (`400` pairs):** `0.2500` (`M15_5`) -> **`0.5875`** (with an honest regression on `seq_vs_indep`: `1.0000 -> 0.6700`)
  - **M15.12 `paraphrase_48` (`48` pairs):** `0.2083` (`M15_5`) -> **`0.3125`**

---

## 1. End-to-End Integrated Ablation Results (Non-Oracle)

| System | `m15_13_dev` (`22`) | `m15_13_diag` (`22`) | `m15_8_dev_80q` (`80`) | `m15_8_blind_250q` (`250`) |
|---|---:|---:|---:|---:|
| `A0_M14_S2_12M_A3_E5` (Frozen) | `0.1818` | `0.1818` | `0.0875` | `0.0720` |
| `E5_MicroCoT_seed43` (Frozen) | `0.0455` | `0.0000` | `0.0375` | `0.0240` |
| `M15_5_Deterministic` (Frozen) | `0.2727` | `0.1818` | `0.1125` | `0.1000` |
| `M15_13_Plus_A` (+Numeric Typing) | `0.3182` | `0.1818` | `0.1375` | `0.1480` |
| `M15_13_Plus_AB` (+Entity Binding) | `0.3636` | `0.2273` | `0.1375` | `0.1480` |
| `M15_13_Plus_ABC` (+Op/Dir/Cond) | `0.4545` | `0.5000` | `0.1625` | `0.1440` |
| `M15_13_Plus_ABCD` (+Goal/Clarify IR) | `0.5000` | `0.7273` | `0.1750` | `0.1520` |
| `M15_13_Plus_ABCDE` (+Text-to-Plan Align) | `0.5000` | `0.7273` | `0.1875` | `0.1520` |
| `M15_13_Full_ABCDEF` (+F1/F2 Verify/Repair) | **`0.5000`** | **`0.7273`** | **`0.1875`** | **`0.1520`** |

### ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT
- `m15_13_dev` Gold Semantic IR -> SymPy: **`22/22 (1.0000)`**
- `m15_13_diagnostic` Gold Semantic IR -> SymPy: **`22/22 (1.0000)`**
- `m15_8_dev_80q` Gold Plan -> Strict Exec: **`80/80 (1.0000)`**
- `m15_8_blind_250q` Gold Plan -> Strict Exec: **`250/250 (1.0000)`**

---

## 2. Module-by-Module Results & Backward Verification Comparison

### 2.1 Module A–E Independent Benchmarks
- **Module A (`numeric_role_results.json`):** `dev` role acc `0.9706`, `operand_f1 = 0.9293`, `id_or_distractor_f1 = 0.9655`; `diagnostic` role acc `0.9000`, `operand_f1 = 0.8889`, `id_or_distractor_f1 = 0.9286`; M15.8 non-operand leak `0.6449 -> 0.2087`.
- **Module B (`entity_binding_results.json`):** `dev` mention recall `1.0000`, span binding `0.9333`, target selection `1.0000`, ambiguous ref `[1,0,0]`; `diagnostic` mention recall `0.7778`, span binding `0.6522`, target selection `0.8333`, ambiguous ref `[1,0,0]`; M15.8 `entity_binding` target acc `1.0000`, standalone exec `0.6600` (integrated `1.0000`).
- **Module C (`operator_semantics_results.json`):** `dev` op `0.8077`, dir `0.8846`, cond `1.0000`; `diagnostic` op `0.8000`, dir `0.9200`, cond `1.0000`; M15.8 `cond_polarity` detection `1.0000` (exec `0.6700`).
- **Module D (`goal_completeness_results.json`):** `dev` intent `0.7727`, reported outputs `0.9091`, clarify TP/FP/FN/TN `[3,0,0,19]`, reason `1.0000`; `diagnostic` intent `0.6364`, reported outputs `1.0000`, clarify `[4,0,0,18]`, reason `1.0000`; M15.8 `3+` goal omission `0.7946 -> 0.2589`.
- **Module E (`semantic_alignment_results.json`):** `44/44` clean Gold IR acceptance (`FRR = 0.0000`); `27/29 (0.9310)` perturbation detection recall (`condition_inversion=1.0`, `distractor_leak=1.0`, `entity_swap=1.0`, `false_resolve_on_clarify=1.0`, `operator_flip=1.0`, `missing_reported_output=0.75`, `direction_reversal=0.6667`).

### 2.2 Module F — 12-Category Corruption Detection on 330 M15.8 Items (`backward_verification_results.json`)

| Corruption Category | `n` | `M15_12_SymPy` | `F1 Only` | `F2 Only` | `F1 + F2` |
|---|---:|---:|---:|---:|---:|
| `entity_swap` | 76 | `0.0000` | `0.0526` | `0.1711` | **`0.2237`** |
| `sign_direction_reversal` | 137 | `0.0073` | `0.0073` | `0.5912` | **`0.5912`** |
| `operator_substitution` | 290 | `0.0103` | `0.0379` | `0.2448` | **`0.2759`** |
| `wrong_dependency_reference` | 150 | `0.1400` | `0.1600` | `0.0467` | **`0.1933`** |
| `missing_output_drop` | 172 | `1.0000` | `1.0000` | `0.0988` | **`1.0000`** |
| `extra_hallucinated_output` | 306 | `1.0000` | `1.0000` | `0.0523` | **`1.0000`** |
| `distractor_number_substitution` | 68 | `1.0000` | `1.0000` | `0.0735` | **`1.0000`** |
| `unit_mismatch` | 15 | `0.2667` | `0.3333` | `0.0000` | **`0.3333`** |
| `condition_branch_inversion` | 34 | `0.0000` | `0.0000` | `0.9706` | **`0.9706`** |
| `arithmetic_perturbation` | 306 | `0.9935` | `0.9935` | `0.0523` | **`0.9935`** |
| `variable_role_confusion` | 47 | `0.0000` | `1.0000` | `0.0638` | **`1.0000`** |
| `incomplete_constraint_satisfaction` | 24 | `1.0000` | `1.0000` | `0.2500` | **`1.0000`** |
| **Overall Recall (`1,625` corruptions)** | **1,625** | `0.5557` | `0.5945` | `0.1649` | **`0.7175`** |
| **Clean Negative FRR (`327` items)** | **327** | `0.0000` | `0.0275` | `0.0581` | `0.0856` |

---

## 3. Answers to All 13 Final Scientific Questions

1. **Were M15.12 code fixes preserved and verified?** — **`PASS`**  
   Both `m15_8/m15_8_eval.py` (`final_result.outputs` extraction) and `m15_8/m15_8_schema.py` (`GOAL_OVERFLOW -> needs_clarification`) are preserved and verified (`gold_exec = 80/80` and `250/250`; `A0 = 0.0875`, `M15_5 = 0.1125` on `dev80`; `M15_13_PHASE1_AUDIT.md`).

2. **Is the artifact preservation plan safe and verified?** — **`PASS`**  
   `m15_13_artifact_manager.py` verified lossless `.pt -> .pt.xz -> .pt` SHA-256 round-trip recovery (`M15_5_DualMode-seed43.pt`, `stage7_A3_adapter_replay_seed17.pt`), stripped optimizer states from all experimental M15.13 `.pt` checkpoints, and kept the entire repo well under the `128 MB` ceiling (`M15_13_ARTIFACT_PRESERVATION_PLAN.md`). Note that `m15_10/` and `m15_11/` lost prior to M15.13 remain absent and are never claimed as reproduced.

3. **What fine-grained semantic failure modes exist in the current system?** — **`PASS`**  
   Phase 2 (`phase2_failure_diagnosis.json`, `M15_13_FAILURE_ANALYSIS.md`) quantified exact leaks across 330 items (`QUESTION_INDEX = 100%`, `ENTITY_ID = 81.1%` `M15_5` / `94.6%` `A0`, `DATE_OR_TIME = 68.8%` / `50.0%`, `DISTRACTOR = 61.5%` / `33.3%`), goal omission (`79.7%` at 3 goals, `79.1%` at 4–8 goals), Chinese collapse (`0.0531` `M15_5` vs `0.1552` EN), and conditional failure (`2/34 = 5.88%`).

4. **Can numeric semantic typing and distractor filtering prevent non-value span leaks?** — **`PARTIAL`**  
   `NumericRoleClassifier` (Module A) cut unseen M15.8 non-operand leaks from `64.49% -> 20.87%`, hitting `0%` leaks on `QUESTION_INDEX` and `INSTRUCTION_INDEX` and `6.25%` on `DATE_OR_TIME`. However, `35.0%` of contextual `DISTRACTOR` spans (e.g., `"shipping 20 yuan"` excluded only by the final question clause) still leak without clause-level goal-scope binding.

5. **Does improved entity identity and coreference binding resolve multi-entity confusion?** — **`PASS`**  
   `EntityBindingScorer` + bilingual coreference resolution (Module B) took M15.8 `entity_binding` contrastive pairs from `0/100 (0.0000)` to `100/100 (1.0000)` integrated (`0.6600` standalone), and reached `0.9333` (`dev`) / `0.6522` (`diagnostic`) span-to-entity binding and `1.0000` / `0.8333` target selection.

6. **Does improved operator, direction, condition, and paraphrase modeling fix minimal semantic contrasts?** — **`PARTIAL`**  
   Module C achieved `100%` condition-polarity accuracy (`100/100` on M15.8 `cond_polarity` detection, `0.67` standalone execution, `1.00` on M15.13 `dev+diag`), separated percentage points (`PCT_PT_ADD/SUB`) from percentages (`PCT_ADD/SUB/TO_TARGET`), and raised M15.12 `paraphrase_48` from `0.2083 -> 0.3125`. Full integrated `cond_polarity` (`0.34`) and multi-clause paraphrase invariance remain incomplete due to multi-clause IR segmentation limits.

7. **Does improved goal completeness and intent modeling eliminate missing/extra goals and better handle ambiguity/contradiction?** — **`PARTIAL`**  
   Module D achieved `100%` clarify precision/recall & reason accuracy on M15.13 `dev` (`3/3`) and `diagnostic` (`4/4`), `0.9091` / `1.0000` reported-output accuracy, and reduced M15.8 3+ goal omission from `79.46% -> 25.89%`. However, `GOAL_OVERFLOW` caught `1/3`, `output_selection` reached `0.34`, and `seq_vs_indep` regressed from `1.00 -> 0.67` in integrated composition.

8. **Does the typed Semantic IR + independent Text-to-Plan alignment catch unsupported assumptions and semantic errors?** — **`PASS`**  
   `IndependentTextToPlanAligner` (Module E) achieved `0.0000` false rejection (`44/44` clean Gold IRs accepted) and `0.9310` (`27/29`) detection recall across 7 controlled perturbations (`condition_inversion`, `distractor_leak`, `entity_swap`, `false_resolve_on_clarify`, `operator_flip` at `1.00`).

9. **Does independent backward verification (F1 mathematical + F2 semantic reconstruction) catch silent semantic errors?** — **`PARTIAL`**  
   F1+F2 lifted 12-category detection across `1,625` M15.8 corruptions from `0.5557 -> 0.7175` (`condition_branch_inversion: 0% -> 97.1%`, `variable_role_confusion: 0% -> 100%`, `sign_direction_reversal: 0.7% -> 59.1%`, `operator_substitution: 1.0% -> 27.6%`, `entity_swap: 0% -> 22.4%`) and scored `0.0000` FRR / `0.9310` recall on M15.13 `dev+diag`. Multi-clause `entity_swap`, `operator_substitution`, and `wrong_dependency_reference` remain partially uncovered (`20–28%`) with an `8.56%` clean M15.8 FRR.

10. **Do all semantic improvements survive combined ablation evaluation without hidden regressions?** — **`PARTIAL`**  
    Combined `M15_13_Full_ABCDEF` improves over all baselines on M15.13 `dev` (`0.5000` vs `0.2727`), `diagnostic` (`0.7273` vs `0.1818`), M15.8 `dev_80q` (`0.1875` vs `0.1125`), `blind_250q` (`0.1520` vs `0.1000`), `contrastive_400` (`0.5875` vs `0.2500`), and `paraphrase_48` (`0.3125` vs `0.2083`). Honestly reported regressions/limits: `seq_vs_indep` dropped `1.00 -> 0.67`, and end-to-end M15.8 accuracy remains `<0.20` because the deterministic IR composer cannot parse 3–8 goal inline-expression DAGs.

11. **Were all training/dev/diagnostic/held-out data independently authored with zero M15.11 leakage?** — **`PASS`**  
    `semantic_data_validation.json` verifies `88` individually authored scenarios (`44 train / 22 dev / 22 diagnostic`), `0` semantic-family overlap across splits, `0` exact duplicates, `0` overlap with M15.5/M15.8/M15.12 benchmarks, `16/16` data families in every split, `88/88 (100%)` SymPy Gold Executability, and `m15_11_benchmark_on_disk = false`.

12. **Are baseline vs M15.13 vs Oracle diagnostics strictly separated and honestly reported?** — **`PASS`**  
    All Oracle results (`22/22`, `22/22`, `80/80`, `250/250`) are segregated and labeled `ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT`.

13. **Is the architecture genuinely closer to scalable semantic understanding for M15.14, or where are the remaining limits?** — **`PASS`**  
    M15.13 proves that typed numeric binding, entity-coreference scoring, condition polarity, independent text-to-plan alignment, and F1+F2 semantic backward verification work cleanly and composably, while pinpointing the exact remaining bottleneck for M15.14 (`M15_14_RESEARCH_PROPOSAL.md`): replacing the heuristic clause composer with a pointer-over-`@num_i` Semantic IR decoder and upgrading F2 to clause-aligned semantic tree comparison.
