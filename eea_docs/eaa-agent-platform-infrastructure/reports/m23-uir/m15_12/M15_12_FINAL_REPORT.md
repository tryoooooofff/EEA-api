# NLA M15.12 Final Research Report — Semantic Understanding, Oracle Ablation & Autonomous Backward Reasoning

**Date**: `2026-12-06`  
**Branch**: `arena/ae3c428d-eea`  
**Compute Environment**: Strict CPU-Only (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`, `2` CPUs, `3.8 GiB` RAM, `0 B` swap, `PyTorch 2.15.0`, `SymPy 1.14.0`)  
**Completion Status**: **`PARTIAL`**

> **Critical Blocker & Integrity Statement**:  
> In the current container, `training/nla/m23-uir/m15_11/` (`m15_11_benchmark_190q.jsonl`, `m15_11_evaluator.py`), `reports/m23-uir/m15_11/` (`final_audit_and_manifest.json`), and `training/nla/m23-uir/m15_10/` (`M15_10_H4_s2ft_seed{43,29,17}_compact.pt.xz`, `M15_10_H4_exp_gcv_domain_seed43_compact.pt.xz`) **do not exist on disk** because the prior turn exceeded the `~128 MB` turn-end patchset artifact cap (`129.13 MB`) and restored to the persisted pre-M15.10 state (`71.91 MB`, `363` files).  
> Per strict M15.12 research integrity rules:
> 1. Zero M15.11 or M15.10 numbers were fabricated, extrapolated, or reconstructed from memory.
> 2. Zero silent checkpoint substitutions were made (`A0`, `E5_MicroCoT`, `M15_5`, and `DualMode` are reported strictly under their exact on-disk identities and SHA-256 checksums).
> 3. Every diagnostic experiment (Phases 1–7) was executed end-to-end on CPU across all surviving frozen models and frozen annotated benchmarks (`m15_8_dev_80q` = `80`, `m15_8_blind_250q` = `250`, `m15_8_contrastive_pairs` = `400` pairs / `800` questions, `m15_5_blind_120q` = `120`, plus `48` newly authored paraphrase/contrast pairs and `30` domain-constraint edge cases).

---

## 1. Asset Preservation, Environment & Evaluation Bugs Discovered (Phase 1 & 2)

- **Environment**: `torch 2.15.0`, `numpy 2.4.6`, `tokenizers 0.23.3`, `sympy 1.14.0`, `CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`.
- **Surviving Frozen Models Evaluated**:
  - `A0_M14_S2_12M_A3_E5` (`neural_only`, `19.38M` params): `s2_12m_kaggle_14m_infer_fp16.zip` (`sha256: a604e35a...`) + `stage7_A3_adapter_replay_seed17.pt` (`sha256: 752c654b...`) + `E5_CorefCombined-seed43.pt` (`sha256: 6411d890...`).
  - `E5_MicroCoT-seed43` (`neural_only`, `sha256: 8ea399f8...`).
  - `M15_5_Deterministic_Runtime` (`deterministic_only`, `m15_5_runtime.py`: `normal` and `thinking` modes).
  - `M15_5_DualMode-seed43.pt` (`sha256: 81b79a5e...`, `156,731` params) — explicitly paired with `E5_MicroCoT-seed43` because upstream `M15_3_C4-seed43.pt` is absent on disk.
- **Two Real Bugs Discovered in Frozen Evaluation & Execution Code**:
  1. **Frozen `m15_8/m15_8_eval.py` Line 269 Adapter Bug**: `evaluate_stage0_baselines_on_records` read `res.get("final", {})` instead of `res.get("final_result", {})`, causing `A0_M14_S2_12M_A3_E5` to silently read an empty dict and falsely score `0.0000` on resolved items in M15.8/M15.9! Using the bug-fixed `final_result` extractor recovers `A0`'s authentic scores (`8.75%` dev, `7.20%` blind).
  2. **Frozen `m15_8/m15_8_schema.py` `GOAL_OVERFLOW` Status Bug**: On gold plans, `execute_m15_8_plan_strict` achieved `79/80` (`0.9875`) on `dev_80q` and `248/250` (`0.9920`) on `blind_250q` (`327/330 = 0.9909`), failing solely on `3` overflow items (`m158_d_036`, `m158_b_097`, `m158_b_109`) where it returned `status="failed"` instead of `"needs_clarification"`.

---

## 2. Baseline Reproduction on Surviving Frozen Benchmarks (Phase 2)

| System | Engine Mode | `m15_8_dev_80q` (`n=80`) | `m15_8_blind_250q` (`n=250`) | Combined `330q` | `m15_5_blind_120q` (`n=120`) |
|---|---|---:|---:|---:|---:|
| `A0_M14_S2_12M_A3_E5` (bug-fixed extractor) | `neural_only` | `7/80` (`0.0875`, partial `0.1144`) | `18/250` (`0.0720`, partial `0.1040`) | `25/330` (`0.0758`) | `8/120` (`0.0667`) |
| `E5_MicroCoT-seed43` | `neural_only` | `3/80` (`0.0375`, partial `0.0875`) | `6/250` (`0.0240`, partial `0.0610`) | `9/330` (`0.0273`) | — |
| `M15_5_Deterministic` (`Normal`) | `deterministic_only` | `9/80` (`0.1125`, partial `0.1816`) | `25/250` (`0.1000`, partial `0.1650`) | `34/330` (`0.1030`) | `57/120` (`0.4750`) |
| `M15_5_Deterministic` (`Thinking` Init) | `deterministic_only` | `9/80` (`0.1125`) | `25/250` (`0.1000`) | `34/330` (`0.1030`) | — |
| `M15_5_Deterministic` (`Thinking` Post) | `deterministic_only` | `9/80` (`0.1125`, ret `1.0`, net `0`) | `25/250` (`0.1000`, ret `1.0`, net `0`) | `34/330` (`0.1030`, FR=`0`) | `57/120` (`0.4750`) |

- **M15.5 Component Accuracy Decomposition (`dev_80q` / `blind_250q`)**:
  - `intent_acc`: `0.9250` / `0.9280`
  - `goal_count_acc`: `0.4875` / `0.5280` (`missing_goal_rate`: `0.4375` / `0.4200`; `extra_goal_rate`: `0.0750` / `0.0520`)
  - `output_count_acc`: `0.5750` / `0.5480`
  - `operator_acc`: **`0.2806` / `0.2768`**
  - `dependency_acc`: `0.6500` / `0.5920`
  - `nonvalue_num_clean_rate`: **`0.2778` / `0.1724`** (**`72%–83%`** of problems with distractors/IDs/dates leak a non-value number into tool arguments!)
- **`M15_5_DualMode-seed43` Structure Head Diagnostic (on `E5_MicroCoT` encoder)**:
  - `goal_count_acc (cap 4)`: `0.4500` / `0.3920`; `output_count_acc (cap 4)`: `0.4500` / `0.4280`; `sequential_acc`: `0.6125` / `0.5480`; `partial_acc`: `0.8375` / `0.7880`.
- **Hardest Categories (`M15_5` / `A0` combined `330q` pattern)**:
  - `multi_entity_coreference`: **`0.0000`** (`0/38`) on BOTH `M15_5` and `A0`!
  - `clarification_partial_info`: **`0.0000`** (`0/15`) on `M15_5`; `0.20–0.40` on `A0`.
  - `conditional_branching`: `0.0000` (`dev`) / `0.0800` (`blind`) on `M15_5`.
  - `combined_seq_indep` & `sequential_multi_goal`: `0.00–0.11` across both systems.

---

## 3. Individual Failure Forensic Taxonomy (`330` M15.8 Items)

Every item in `dev_80q + blind_250q` (`330` items) was classified by **earliest observable error** (`reports/m23-uir/m15_12/failure_taxonomy.json`):

| Earliest Observable Error | `M15_5_Thinking` (`296` fails) | Share of `M15_5` Fails | `A0_Neural` (`305` fails) | Share of `A0` Fails |
|---|---:|---:|---:|---:|
| `missing_goal` | `92` | `31.1%` | `144` | `47.2%` |
| `numeric_role_confusion` | `59` | `19.9%` | `32` | `10.5%` |
| `wrong_operator` | `33` | `11.1%` | `32` | `10.5%` |
| `misinterpreted_condition` | `32` | `10.8%` | `31` | `10.2%` |
| `wrong_intent` | `24` | `8.1%` | `19` | `6.2%` |
| `entity_identity_confusion` | `21` | `7.1%` | `38` | `12.5%` |
| `unit_confusion` | `19` | `6.4%` | `0` | `0.0%` |
| `incorrect_dependency` | `6` | `2.0%` | `0` | `0.0%` |
| `missing_output` | `5` | `1.7%` | `3` | `1.0%` |
| `failed_verification` / `wrong_solving` | `4` | `1.4%` | `5` | `1.6%` |
| `extra_goal` / `wrong_equation` | `1` | `0.3%` | `1` | `0.3%` |

- **Top Co-Occurrence Chains (`M15_5`)**: `failed_verification+wrong_operator` (`253`), `failed_verification+missing_goal` (`139`), `failed_verification+incorrect_dependency` (`127`), `missing_goal+wrong_operator` (`127`), `failed_verification+missing_output` (`121`), `numeric_role_confusion+wrong_operator` (`59`).
- **Representative Failure Traces**:
  - `numeric_role_confusion` (`m158_d_001`): `"A café starts with 120 bagels, sells 45 before 9am, and packs the remaining bagels equally into 5 crates..."` -> `9am` (`DATE_OR_TIME`) contaminates the numeric argument pool, yielding `failed` instead of `15.0`.
  - `wrong_operator` (`m158_d_002`): `"书店进了 80 本新书，先卖出 26 本，剩下的再翻倍补货..."` -> implicit constant `翻倍` (`@const_2`) misparsed; predicts `212.0` instead of `108.0`.
  - `missing_goal` (`m158_d_005`): `"先解方程 4*x + 8 = 44 求出 x，再用 x 加上 15。"` -> stops after goal 1 (`[9.0]`) and drops goal 2 (`24.0`).
  - `entity_identity_confusion` (`m158_d_011`): `"分别算出边长 7 cm 正方形的周长，以及长 12 cm 宽 5 cm 矩形的面积。"` -> computes `28.0` then reuses `7*7 = 49.0` instead of `12*5 = 60.0`.

---

## 4. Mandatory Oracle Ablation Study (Phase 3 — `330` Items)

> **Explicit Separation**: All `Condition B–E` rows below are **`ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT`**.

| Condition | Label | Exact Hits (`330q`) | Exact Acc | Δ vs Baseline |
|---|---|---:|---:|---:|
| `A_neural_A0` | Baseline (Neural) | `25/330` | `0.0758` | `—` |
| `A_det_M15_5_Thinking` | Baseline (Deterministic) | `34/330` | `0.1030` | `—` |
| `B1_OracleGoalInv_A0_neural` | **ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT** | `35/330` | `0.1061` | `+0.0303` vs `A0` |
| `B2_OracleGoalInv_M15_5_det` | **ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT** | `37/330` | `0.1121` | `+0.0091` vs `M15_5` |
| `C_iso1_OracleClarifyOnly_M15_5` | **ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT** | `47/330` | `0.1424` | `+0.0394` vs `M15_5` |
| `C_iso2_OracleDistractorRoleFilter_M15_5` | **ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT** | `50/330` | `0.1515` | `+0.0485` vs `M15_5` |
| `C_iso3_OracleOutputSelection_M15_5` | **ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT** | `41/330` | `0.1242` | `+0.0212` vs `M15_5` |
| `C_iso4_OracleCleanClauses_M15_5` | **ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT** | `54/330` | `0.1636` | `+0.0606` vs `M15_5` |
| `C_full_OracleSemanticIR_strict_exec` | **ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT** | `327/330` | **`0.9909`** | **`+0.8879`** vs `M15_5` (`+0.8273` vs `C_iso4`) |
| `D_OracleEquation_SymPySolver` | **ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT** | `330/330` | **`1.0000`** | **`+0.8970`** vs `M15_5` |
| `E_OracleBackwardSelection (A0/M15_5/B2)` | **ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT** | `65/330` | `0.1970` | `+0.0940` vs `M15_5` |

**Decisive Insight**: Fixing goal decomposition alone (`Condition B`) yields only `+0.91` to `+3.03 pp`; adding distractor/ID filtering + output selection reaches `16.36%`. The **`+82.73 pp` cliff (`16.36% -> 99.09% / 100.00%`)** lies entirely in **clause-level semantic representation (operator, entity-operand binding, condition guard, and dependency graph)**.

---

## 5. Autonomous Equation Generation & Paraphrase / Minimal-Contrast Invariance (Phase 4)

### 5.1 Equation Generation vs Solving (8 Metrics, `330` M15.8 Items)
| Metric | `M15_5_Deterministic` | `A0_Neural` | `Gold_SymPy_UpperBound` |
|---|---:|---:|---:|
| 1. Variable definition acc | `0.5182` | `0.3970` | `1.0000` |
| 2. Entity-variable alignment acc | `0.8152` | `0.8030` | `1.0000` |
| 3. **Equation semantic acc** | **`0.1061`** | **`0.0758`** | `1.0000` |
| 4. Relationship direction acc (asym) | `0.1200` | `0.0600` | `—` |
| 5. Unit consistency rate | `0.0244` | `0.0732` | `—` |
| 6. Constraint completeness rate | `0.0517` | `0.1379` | `—` |
| 7. **Solvability rate** | `0.6242` | **`0.9727`** | `1.0000` |
| 8a. Solution acc given solvable | `0.1650` | `0.0623` | `1.0000` |
| 8b. Overall solution acc | `0.1030` | `0.0758` | `1.0000` |

`A0` generates syntactically solvable expressions **`97.27%`** of the time, yet **`92.42%`** of its generated equations are semantically wrong!

### 5.2 Minimal Semantic Contrast & Paraphrase Invariance
- **Surviving `m15_8_contrastive_pairs` (`400` pairs = `800` questions)**:
  - `M15_5`: overall item `0.3325`, pair-both-correct `0.2500`, sensitivity `0.5025` (`seq_vs_indep = 1.000`, **`cond_polarity = 0.000`**, **`entity_binding = 0.000`**, **`output_selection = 0.000`**).
  - `A0`: overall item `0.2687`, pair-both-correct **`0.0875`**, sensitivity `0.4225` (`entity_binding` sensitivity = **`0.0500`**!).
- **Newly Authored `48`-Pair (`96`-Item) Bilingual Paraphrase & Contrast Probe (`m15_12_paraphrase_contrast_diag.jsonl`)**:
  - Meaning-preserving paraphrases (`24` pairs): `M15_5` invariance `0.4583` (`both_correct = 0.1250`), `A0` invariance **`0.3750`** (`both_correct = 0.2917`). Example (`para_00`): `"A store had 120 apples and sold 45..."` -> both get `75.0`; passive `"45 apples were sold by a store that originally had 120 apples..."` -> `M15_5` outputs **`-75.0`** and `A0` outputs **`2.667`**.
  - Minimal semantic contrasts (`24` pairs): `M15_5` sensitivity `0.4167` (`both_correct = 0.2917`), `A0` sensitivity `0.4583` (`both_correct = 0.1250`).

---

## 6. Autonomous Backward Reasoning, 12-Category Error Injection & Constraint Verification (Phase 5)

### 6.1 Natural Model Errors ONLY (`330` M15.8 Items, `M15_5` had `296` Errors / `34` Correct)
| Verifier | Precision | Recall | F1 | False Rejection Rate |
|---|---:|---:|---:|---:|
| `M15_5_Native_Verifier` | `1.0000` | **`0.0135`** (`4/296`) | `0.0267` | `0.0000` |
| `DualMode_VerifyHead_on_E5` (`E5_MicroCoT` encoder) | `0.9326` | `0.2804` (`83/296`) | `0.4312` | **`0.1765`** (`6/34`) |
| `Independent_SymPy_Ledger_Verifier` (no gold) | `1.0000` | **`0.4561`** (`135/296`) | **`0.6265`** | **`0.0000`** |

### 6.2 Controlled Error Injection — Negative Controls (`327` Clean Gold) & All 12 Corruption Categories
- **Negative Controls (Clean Gold False Rejection Rate)**: `M15_5_Native = 0.0550` (`18/327`), `DualMode_VerifyHead = 0.1193` (`39/327`), `SymPy_Backward_Verifier = 0.0000` (`0/327`).
- **12 Corruption Detection Rates** (`excluded_invalid_n` enforced per category):

| Corruption Category | Tested `n` (Excl) | `M15_5_Native` | `DualMode` (Unassisted) | `SymPy_Backward` (No Gold Sem.) | `SymPy + Semantic Alignment` |
|---|---:|---:|---:|---:|---:|
| `entity_swap` | `76` (`251`) | `0.105` | `0.224` | **`0.000`** | `1.000` |
| `sign_direction_reversal` | `137` (`190`) | `0.044` | `0.190` | **`0.007`** | `1.000` |
| `operator_substitution` | `290` (`37`) | `0.048` | `0.179` | **`0.010`** | `1.000` |
| `wrong_dependency_reference` | `150` (`177`) | `0.053` | `0.227` | `0.140` | `1.000` |
| `missing_output_drop` | `172` (`155`) | `0.029` | `0.401` | **`1.000`** | `1.000` |
| `extra_hallucinated_output` | `306` (`21`) | `0.065` | `0.049` | **`1.000`** | `1.000` |
| `distractor_number_substitution` | `68` (`259`) | `0.029` | `0.250` | **`1.000`** | `1.000` |
| `unit_mismatch` | `15` (`312`) | `0.000` | `0.000` | `0.267` | `1.000` |
| `condition_branch_inversion` | `34` (`293`) | `0.000` | `0.294` | **`0.000`** | `1.000` |
| `arithmetic_perturbation` | `306` (`21`) | `0.098` | `0.199` | **`0.994`** | `0.994` |
| `variable_role_confusion` | `47` (`280`) | `0.362` | `0.298` | **`0.000`** | `1.000` |
| `incomplete_constraint_satisfaction` | `21` (`306`) | `0.000` | `0.095` | **`1.000`** | `1.000` |

### 6.3 Domain & Logical Constraint Verification (`30` Cases)
- **`30/30 = 1.0000`** (`TP = 15` impossible violations flagged, `TN = 15` valid edge cases passed, `FP = 0`, `FN = 0`), cleanly passing `-15 C`, `-8.5 m`, `-$250` delta, `150%`/`320%` growth, `0`, fractional mean `3.5`, while catching negative/fractional discrete counts, probabilities outside `[0, 1]`, triangle inequality `(3,4,10)`, negative area/mass/speed, division by zero, `meters + seconds`, and invalid remainders.

---

## 7. Ranked Bottleneck Summary & Direct Answers to the 10 Final Scientific Questions

### Ranked Bottlenecks (by Causal Oracle Attribution & Error Share)
1. **#1 Clause-Level Semantic Representation & Equation Formulation (`+82.73 pp` Oracle IR jump `16.36% -> 99.09%`; `equation_semantic_acc = 7.58%–10.61%`)**: Models fail to bind verbs/prepositions/passive clauses/implicit constants (`翻倍`, `half`, `both`, `< / >`) to operators, operand order, and conditional guards.
2. **#2 Numeric Role Grounding & Distractor/ID Isolation (`72%–83%` leak rate; `+4.85 pp` isolated oracle gain; `59/296` earliest fails)**: `DATE_OR_TIME`, `ENTITY_ID`, and `DISTRACTOR` spans leak straight into arithmetic operands.
3. **#3 Goal Decomposition & Multi-Entity Coreference (`missing_goal = 31.1%` M15.5 / `47.2%` A0; `0/38` on `multi_entity_coreference`)**: Sequential/multi-goal problems drop tail goals or bind across entities (`m158_d_011`).
4. **#4 Semantic Blindness in Backward Verification (`1.35%` native natural recall; `0.0%–1.0%` detection on entity swap, sign reversal, operator swap, condition inversion)**: Arithmetic self-consistency cannot verify meaning.
5. **#5 Clarification/Overflow & Output Selection (`+3.94 pp` / `+2.12 pp` isolated gains; `3/330` `GOAL_OVERFLOW` executor bug)**.
6. **Non-Bottleneck — Symbolic Solving (`Condition D = 330/330 = 100.00%`)**.

### Direct Answers to the 10 Final Scientific Questions

1. **What exact percentages did the preserved baselines reproduce?**  
   - On `M15.11 190q` and `M15.10 H4`: **BLOCKED** (those files are missing on disk after the container restored to the `71.91 MB` pre-M15.10 state).  
   - On surviving frozen benchmarks (`m15_8_dev_80q` / `m15_8_blind_250q` / `m15_5_blind_120q`): `A0` (bug-fixed `final_result` extractor) = `8.75% / 7.20% / 6.67%`; `E5_MicroCoT` = `3.75% / 2.40%`; `M15_5_Deterministic` (`normal = thinking`, `net_gain = 0`) = `11.25% / 10.00% / 47.50%`.
2. **What are the top 5 earliest-observable failure categories?**  
   For `M15_5_Thinking` (`296` failures): (1) `missing_goal` (`92`, `31.1%`), (2) `numeric_role_confusion` (`59`, `19.9%`), (3) `wrong_operator` (`33`, `11.1%`), (4) `misinterpreted_condition` (`32`, `10.8%`), (5) `wrong_intent` (`24`, `8.1%`), followed closely by `entity_identity_confusion` (`21`, `7.1%`) and `unit_confusion` (`19`, `6.4%`). For `A0` (`305` failures): `missing_goal` (`144`, `47.2%`), `entity_identity_confusion` (`38`, `12.5%`), `wrong_operator` (`32`), `numeric_role_confusion` (`32`), `misinterpreted_condition` (`31`).
3. **Does Oracle Goal Inventory (Condition B) significantly improve performance?**  
   **No — only marginally (`+0.91 pp` on `M15_5`: `10.30% -> 11.21%`; `+3.03 pp` on `A0`: `7.58% -> 10.61%`).** Even after handing the model exact clause boundaries and goal counts, downstream semantic grounding still fails on `~89%` of items.
4. **What happens under Oracle Semantic Representation (Condition C) and Oracle Equations (Condition D)?**  
   **Accuracy jumps `+82.73 pp` from `16.36%` (`C_iso4`) to `99.09%` (`327/330`) under `Condition C`, and reaches `100.00%` (`330/330`) under `Condition D` (SymPy).** Both are `ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT`.
5. **Is the bottleneck equation construction or equation solving?**  
   **Equation construction (`90%–92%` failure), NOT solving (`100.00%` SymPy accuracy).** `A0` achieves `97.27%` syntactic solvability yet only `7.58%` semantic equation accuracy (`M15_5`: `62.42%` solvable vs `10.61%` semantic accuracy).
6. **How robust are models to paraphrases vs minimal semantic contrasts?**  
   **Fragile on both.** On `400` surviving `m15_8_contrastive_pairs`, `M15_5` reaches `25.00%` pair accuracy (`0.0%` on `cond_polarity`, `entity_binding`, `output_selection`) and `A0` reaches `8.75%` (`0.05` sensitivity on `entity_binding`). On `48` paraphrase/contrast pairs, `A0` maintains only `37.50%` invariance under meaning-preserving paraphrases (`M15_5`: `45.83%`).
7. **Does autonomous backward verification reliably distinguish correct from incorrect answers?**  
   **No for semantic errors; yes for structural/arithmetic errors.** Native `M15_5` catches only `1.35%` (`4/296`) of natural errors (`5.50%` clean FRR). Independent SymPy verification catches `45.61%` (`135/296`) of natural errors (`0.0%` FRR) and `99.4%–100.0%` of structural/arithmetic/distractor/output corruptions, yet **`0.0%–1.0%`** of semantic corruptions (`entity_swap`, `sign_direction_reversal`, `operator_substitution`, `condition_branch_inversion`, `variable_role_confusion`).
8. **Why does Thinking mode show ~0 net revision gain?**  
   Because `M15_5`'s backward verifier only fires on narrow equation/ratio/pct regexes (`1.35%` error recall on natural failures) and checks arithmetic self-consistency against the model's own misparsed operation — so wrong semantic parses pass verification trivially without triggering revision (`net_gain = 0`).
9. **Which domain and logical constraints can be verified deterministically without overfitting?**  
   Physical non-negativity (area/mass/scalar speed/discrete counts), integer constraints on discrete entities, probability bounds `[0, 1]`, triangle inequality, division-by-zero, dimensional compatibility, partition sums, and valid modulo remainders — achieving `30/30` (`100%`) while preserving signed temperatures/coordinates/deltas, `>100%` growth, and `0`.
10. **What exact architectural, data, and training changes are justified for M15.13?**  
    (1) Replace pooled/regex parsing with a **clause-level span-pointer semantic IR grounder** predicting span roles, entity pointers, operators, and conditional guards; (2) train with **coupled paraphrase-invariance + minimal-contrast objectives**; (3) pair a **SymPy structural/domain constraint gate** (`0%` FRR) with **text-to-semantic clause entailment verification**; (4) restore/re-pin `M15.11` & `M15.10` with compact `<15 MB` checkpoint artifacts so snapshot caps never truncate experiments.
