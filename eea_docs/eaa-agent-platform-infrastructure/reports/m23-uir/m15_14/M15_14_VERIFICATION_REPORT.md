# M15.14 Phase 5 — Alignment (E) & Independent Backward Verification (F1 + F2) Report

**Date:** `2026-12-06`  
**Artifacts:** `backward_verification_results.json`, `controlled_error_injection_results.json`

---

## 1. Why E and F Added Virtually Zero End-to-End Improvement on Blind250 (`15.20% -> 15.20%`)

Tracking all `212` natural failures entering Module E and F on `m15_8_blind_250q` across the 6 separated verification stages explains the flat curve:

| Dataset | Natural Failures Entering E/F | E Detected Error | F (M13) Detected | F2 (M14) Detected | E Executed Repair | Fixed Answer | False Alarm on Correct | Damaged Correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `m15_8_dev_80q` (`80`) | `66` | `17` (`25.8%`) | `17` | **`24`** (`36.4%`) | `1` | `1` | `6` | `0` |
| `m15_8_blind_250q` (`250`) | `212` | `32` (`15.1%`) | `31` | **`41`** (`19.3%`) | `1` | **`0`** | `13` | `0` |
| `m15_14_dev_40q` (`40`) | `23` | `5` (`21.7%`) | `5` | **`9`** (`39.1%`) | `0` | **`0`** | `1` | `0` |

**Three Structural Causes:**
1. **Detection Without Repair (`Blind250`: `32` detected, `1` repaired, `0` fixed):** `_attempt_safe_ir_repair` only implements 4 narrow patches (`clarify`, `SUB` reversal/`PCT_PT`, distractor strip, `report_to_user=True`). It has **no repair mechanism** for missing multi-clause goals (`13/17` regressions), missing operators, or independent-vs-sequential splitting.
2. **Stale Issue List Bug in `run_full_abcdef` (`m15_13_integrated_eval.py:281`):** Module F passed `al["issues"]` (already consumed by Module E) instead of `ver["f1_issues"] + ver["f2_issues"]` into `_attempt_safe_ir_repair`, guaranteeing `0` non-div0 repairs from Module F.
3. **False Alarms on Correct Candidates (`13/38` on `Blind250`):** Without strict clause-level grounding, `E`/`F2` raised false alarms on 34% of correct `Blind250` answers; only the narrow scope of `_attempt_safe_ir_repair` prevented answer damage (`0` damaged).

---

## 2. Controlled Error Injections (12 Classes on Unseen `M15.14 dev_40q`, Strictly Separated from Natural Errors)

Separating **F1 (Mathematical Consistency)** from **F2 (Independent Semantic Reconstruction)** on `172` controlled corruptions + `40` clean negatives (`m15_14_dev_40q`):

| Verifier | TP (`/172`) | FP (`/40`) | Precision | Recall | Clean FRR |
|---|---:|---:|---:|---:|---:|
| `F1_Math_Only` | `35` | `0` | **`1.0000`** | `0.2035` | **`0.0000`** |
| `F1_F2_M13` | `73` | `4` | `0.9481` | `0.4244` | `0.1000` |
| `F1_F2_M14_Independent` | **`98`** | `5` | **`0.9515`** | **`0.5698`** | `0.1250` |

### Per-Error-Class Recall (`M15.14 dev_40q`)

| Error Class | Applicable (`n`) | `F1 Math Only` | `F1+F2 (M13)` | `F1+F2 (M14 Independent)` |
|---|---:|---:|---:|---:|
| `entity_swap` | 4 | `0.000` | `0.750` | `0.750` |
| `relationship_reversal` | 9 | `0.000` | `0.111` | `0.111` |
| `operator_substitution` | 30 | `0.000` | `0.167` | `0.200` |
| `condition_polarity_inversion` | 6 | `0.000` | **`1.000`** | **`1.000`** |
| `variable_role_substitution` | 5 | `0.000` | **`1.000`** | **`1.000`** |
| `missing_goal` | 17 | `0.000` | `0.471` | **`0.706`** |
| `extra_goal` | 36 | `0.000` | `0.139` | **`0.361`** |
| `missing_output` | 8 | `0.000` | `0.500` | **`1.000`** |
| `incorrect_dependency_edge` | 17 | `0.000` | `0.059` | **`0.529`** |
| `numeric_perturbation` | 36 | **`0.972`** | **`0.972`** | **`0.972`** |
| `unit_mismatch` | 4 | `0.000` | `0.000` | `0.000` |

**Answer to Research Question 6:** F1 mathematical consistency checks almost exclusively arithmetic perturbation (`97.2%`) and catches **`0.0%`** of all 10 semantic corruptions (`entity_swap`, `operator_substitution`, `condition_polarity_inversion`, `missing_goal`, `incorrect_dependency_edge`, etc.). Independent semantic reconstruction (`F2`) is strictly necessary to detect semantic errors (`0.2035 -> 0.5698` recall on `dev40`; `0.5557 -> 0.7175` on `M15.8 330`), yet keyword-based F2 reconstruction still misses most `operator_substitution` (`80%`) and `relationship_reversal` (`88.9%`) on multi-clause unseen domains while introducing `10%–12.5%` false rejection on unfamiliar phrasing.
