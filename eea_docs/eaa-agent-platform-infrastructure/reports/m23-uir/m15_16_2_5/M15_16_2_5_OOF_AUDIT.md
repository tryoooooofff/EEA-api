# NLA M15.16.2.5 — Leakage, Out-of-Fold (OOF) Provenance, Calibration & Anti-Hardcoding Audit

**Milestone:** `NLA M15.16.2.5`  
**Audit Date:** `2026-12-07`  
**Base Commit:** `2db70bf` (`NLA-M15.16.2.4-WorkingMemory-v1.0`)  
**CPU-Only Gate:** Enforced (`CUDA_VISIBLE_DEVICES=""`, `torch.device("cpu")`)

---

## 1. Benchmark Split Isolation & Zero-Overlap Audit (`leakage_audit_report.json`)

The M15.16.2.5 zero-overlap bilingual benchmark (`800` total examples + `80` independent Chinese/Mixed challenge examples) partitions entities, predicates, scenario families, template skeletons, and exact normalized texts with **zero cross-split overlap**:

| Split | N | En / Zh / Mixed | Public Inputs | Private Gold Labels |
|---|---:|---|---|---|
| `Train320` | 320 | 189 / 109 / 22 | `m15_16_2_5_train_320.jsonl` | Included in `train_320` |
| `Dev120` | 120 | 73 / 39 / 8 | `m15_16_2_5_dev_120.jsonl` | Included in `dev_120` |
| `Sealed200` | 200 | 119 / 67 / 14 | `m15_16_2_5_sealed_200_inputs.jsonl` | `.private_labels/m15_16_2_5_sealed_200_gold.jsonl` (gitignored, excluded from public release) |
| `Blind160` | 160 | 96 / 53 / 11 | `m15_16_2_5_blind_160_inputs.jsonl` | `.private_labels/m15_16_2_5_blind_160_gold.jsonl` (gitignored, excluded from public release) |
| `ZhChallenge80` | 80 | 0 / 70 / 10 | `m15_16_2_5_zh_challenge_80.jsonl` | Included in `zh_challenge_80` |

**Pairwise Leakage Matrix (`Train320`, `Dev120`, `Sealed200`, `Blind160` — all 6 pairs):**
- `exact_norm_text_overlap`: **0**
- `entity_overlap_count`: **0**
- `predicate_overlap_count`: **0**
- `base_pair_group_overlap_count`: **0**
- `template_skeleton_overlap_count`: **0**
- `ZhChallenge80` cross-check: **0** entity/predicate/text overlap against `Train320` & `Dev120`.

---

## 2. Historical Selection-Leakage Repair (`m15_16_2_4` vs `m15_16_2_5`)

1. **Historical Defect Identified in Phase 1:** `m15_16_2_4_boundary.py::train_boundary_model()` evaluated `dv_cache` every 5 epochs during Stage-1 training to select the best checkpoint, and `m15_16_2_4` used only 10-fold random/entity-disjoint splits without predicate/construction or scenario-family grouping.
2. **M15.16.2.5 Repair (`m15_16_2_5_phase2_oof.py::train_fold_stage1_no_val_leak`):**
   - Every fold Stage-1 model trains on a **fixed 24-epoch cosine LR schedule** with **zero validation checkpoint selection** (`fold_va` is never inspected during Stage-1 training or checkpoint selection).
   - Both Stage-1 `s43/s44/s45` anchors and all 6 OOF caches follow strict fold isolation.

---

## 3. OOF Leakage Gradient & Provenance (`oof_leakage_and_provenance_audit.json`)

Evaluating Stage-1 `B_biaffine_span` (`1,773,554` trainable params) on `Train320` across 6 OOF schemes demonstrates why non-grouped cross-validation severely underestimates real unseen generalization errors:

| OOF Scheme | Folds | Exact Idx Overlap | Entity Overlap | Scenario Overlap | Predicate Overlap | Construction Overlap | Train320 OOF Frame EM | Train320 OOF Core F1 | Error Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `in_sample_diag` | 1 | 320 | 100% | 100% | 100% | 100% | `1.0000` | `1.0000` | `0.0000` |
| `random_4fold` | 4 | 0 | 245 | 83 | 67 | 56 | `0.8656` | `0.9563` | `0.1344` |
| `scenario_family_disjoint_4fold` | 4 | 0 | 132 | 0 | 66 | 56 | `0.5813` | `0.8954` | `0.4187` |
| `predicate_construction_disjoint_4fold` | 4 | 0 | 252 | 100 | 0 | 40 | `0.5344` | `0.7917` | `0.4656` |
| `entity_disjoint_4fold` | 4 | 0 | 0 | 28 | 63 | 52 | `0.1969` | `0.8175` | `0.8031` |
| `combined_strict_grouped_4x4` | 16 | 0 | 0 | 0 | 0 | 0 | `0.0250` | `0.5801` | `0.9750` |

**Stage-1 Anchor Reference on Zero-Overlap `Dev120`:** `s43 = 0.1583/0.7917`, `s44 = 0.1417/0.8237`, `s45 = 0.1167/0.7725` (**3-seed mean `0.1389 / 0.7960`**). Notice `entity_disjoint_4fold` (`0.1969 / 0.8175`) and `combined_strict_grouped_4x4` (`0.0250 / 0.5801`) bracket true unseen generalization (`0.1389`), whereas `in_sample_diag` (`1.0000`) and `random_4fold` (`0.8656`) wildly overstate Stage-1 accuracy.

---

## 4. Empirical Causal Proof: Leaky OOF vs Strict Mixed Grouped OOF (`phase10_oof_regimes_3seed.json`)

Training `Cand E_v2` across 3 seeds (`43, 44, 45`) under each OOF training pool proves that training on leaky OOF causes controller collapse (near-zero revision behavior), while mixing all 4 grouped OOF regimes yields the strongest unseen bilingual generalization:

| Training OOF Regime (3 Seeds) | Dev120 EM (mean±std) | Dev120 Core F1 | ZhChallenge80 EM (mean±std) | ZhChallenge80 Core F1 | Behavior Diagnosis |
|---|---:|---:|---:|---:|---|
| `in_sample_diag` | `0.1639 ± 0.0040` | `0.7951 ± 0.0058` | `0.0667 ± 0.0059` | `0.7238 ± 0.0071` | Near-zero corrections (`0–1/120` Dev, `0–1/80` Zh); Stage-1 looked 100% accurate during training |
| `random_4fold` | `0.1611 ± 0.0040` | `0.7878 ± 0.0027` | `0.0750 ± 0.0000` | `0.6993 ± 0.0090` | Severe under-correction (`0–1` fixes); Core F1 drops below Stage-1 (`0.7200` on Zh80) |
| `entity_disjoint_4fold` | `0.1194 ± 0.0104` | `0.7801 ± 0.0042` | `0.1042 ± 0.0425` | `0.7720 ± 0.0056` | Over-aggressive edits on Dev120 without diverse failure calibration |
| `combined_strict_grouped_4x4` | `0.1333 ± 0.0068` | `0.7900 ± 0.0170` | `0.0958 ± 0.0562` | `0.7604 ± 0.0133` | High difficulty (`2.5%` OOF EM, smaller `~140`-ex folds); slower stopping (`2.91` iters) |
| **4-Scheme Mixed Grouped OOF (`Cand E_v2`)** | **`0.1778 ± 0.0104`** | **`0.8207 ± 0.0124`** | **`0.1750 ± 0.0568`** | **`0.7676 ± 0.0210`** | Optimal mix of extreme (`4x4`) + moderate (`entity`, `pred_con`, `scenario`) error signals (`+10.8 pp` Zh80 EM vs leaky OOF) |

---

## 5. Calibration Audit (`phase5_calibration_and_frozen_config.json`)

5-fold out-of-fold calibration on `Dev120` (`Cand E_v2 s44`) before freezing thresholds for Phase 8:
- **Stop Head ECE:** `0.3525 -> 0.0391` (`-88.9%` calibration error; `T_stop_s44 = 5.0`).
- **Verify Head ECE:** `0.5979 -> 0.0481` (`-92.0%` calibration error; `T_verify_s44 = 5.0`).
- **Frozen Operating Point (Never Tuned on Sealed200/Blind160):** `tau_verify = 0.45`, `tau_stop = 0.55`, `tau_target = 0.35`, `n_iters_max = 4`, `token_budget = 128`.

---

## 6. Anti-Hardcoding & Frozen One-Time Holdout Audit

1. **No Language-Branch Hardcoding (`phase7_multilingual_chinese_report.json`):** Dev120 loop behavior shows natural uncertainty-driven iteration allocation across languages (`en`: `early_stop_step1 = 0.6164`, `mean_iters = 1.630`; `zh`: `early_stop_step1 = 0.2821`, `mean_iters = 2.333`, Core F1 `0.7754 -> 0.8219`; `mixed`: `early_stop_step1 = 0.2500`, `mean_iters = 1.875`, EM `0.1250 -> 0.2500`).
2. **One-Time Frozen Evaluation Discipline (`phase8_frozen_sealed_and_blind_results.json`):** `Sealed200` and `Blind160` private labels were opened **exactly once** in Phase 8 after Phases 1–7 were complete and operating parameters were frozen. Phase 10 data-scaling, OOF-regime, depth, and Pareto studies evaluated **exclusively** on `Dev120` and `ZhChallenge80`.
