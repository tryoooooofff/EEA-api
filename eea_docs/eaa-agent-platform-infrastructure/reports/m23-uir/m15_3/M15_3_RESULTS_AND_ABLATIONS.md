# M15.3 Results, Controlled Ablations, & 3-Seed Evaluation

**Status**: `FINAL` (All evaluations run on SHA-256 locked `m15_3_unseen_200q.jsonl`, `m15_2_unseen_200q.jsonl`, `m15_1_unseen_200q.jsonl`, historical regression suites, 4-case 5–10 entity WM benchmark, and 10 live stress probes `P1–P10`; see `summary_metrics.json`).

---

## 1. Balanced 3-Seed Comparison on `m15_3_unseen_200q.jsonl` (`Seeds 17, 29, 43`, `n = 200`)

| Metric | `B0_A4` (M15.1, `3 seeds`) | `M15_2_B4` (M15.2, `3 seeds`) | **`M15_3_C4` (Full, `3 seeds`)** | `C4` vs `M15_2_B4` |
|---|---:|---:|---:|---:|
| **Pass-1 Accuracy** | `0.1217 ± 0.0029` | `0.1267 ± 0.0076` | **`0.3767 ± 0.0189`** | `+0.2500` |
| **Final Accuracy** | `0.1217 ± 0.0029` | `0.0750 ± 0.0100` | **`0.4267 ± 0.0284`** | **`+0.3517`** |
| **Correction Delta (`Final - Pass1`)** | `+0.0000 ± 0.0000` | `-0.0517 ± 0.0029` | **`+0.0500 ± 0.0132`** | **`+0.1017`** |
| **False Reversal Rate (`R->W`)** | `0.0000 ± 0.0000` | `0.4096 ± 0.0447` | **`0.0227 ± 0.0170`** | **`-0.3869`** |
| **E2E Causal Loc Step Exact (err-only)** | `0.0000 ± 0.0000` | `0.1067 ± 0.0166` | **`0.3742 ± 0.0913`** | **`+0.2675`** |
| **E2E Causal Loc Within-1 (err-only)** | `0.0000 ± 0.0000` | `0.2153 ± 0.0310` | **`0.5636 ± 0.0775`** | **`+0.3483`** |
| **E2E 17-Class Error-Type Macro-F1** | `0.0109 ± 0.0003` | `0.0080 ± 0.0075` | **`0.3059 ± 0.0366`** | **`+0.2979` (`38.2x`)** |
| **Diag Loc Step Exact (`Diag-Repair`)** | `unsupported` | `0.0213 ± 0.0000` | **`0.5018 ± 0.0546`** | **`+0.4805` (`23.6x`)** |
| **Diag 17-Class Macro-F1 (`Diag-Repair`)** | `unsupported` | `0.0068 ± 0.0001` | **`0.8039 ± 0.0205`** | **`+0.7971` (`118x`)** |
| **Prefix Preservation Rate** | `unsupported` | `0.5069 ± 0.0120` | **`0.8952 ± 0.0151`** | **`+0.3883`** |
| **Minimal Edit Efficiency** | `unsupported` | `0.5168 ± 0.0195` | **`0.7976 ± 0.0202`** | **`+0.2808`** |
| **Dependency Recompute Accuracy** | `unsupported` | `0.0944 ± 0.0096` | **`0.3611 ± 0.0333`** | **`+0.2667`** |
| **Repaired Plan Answer Accuracy** | `unsupported` | `0.1130 ± 0.0170` | **`0.3889 ± 0.0294`** | **`+0.2759`** |
| **Rollback Guard Precision (valid kept)** | `1.0000 ± 0.0000` | `0.0741 ± 0.0641` | **`1.0000 ± 0.0000`** | **`+0.9259`** |
| **`exec_feedback_recovery` Accuracy** | `0.3833 ± 0.0144` | `0.1250 ± 0.0000` | **`0.7167 ± 0.1528`** | **`+0.5917`** |
| **`entities >= 5` Accuracy** | `0.0147 ± 0.0000` | `0.0245 ± 0.0085` | **`0.2696 ± 0.0339`** | **`+0.2451` (`11.0x`)** |
| **WM State Preservation (4–10 entities)** | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | **`1.0000 ± 0.0000`** | `0.0000` |
| **Live Probes `P1–P10`** | `0.2000 ± 0.0000` | `0.2667 ± 0.0577` | **`0.5667 ± 0.0577`** | **`+0.3000`** |

Per-seed `C4` results on `m15_3_unseen_200q.jsonl`:
- **Seed 17**: `0.385 -> 0.450 (+0.065)`, `W->R=14, R->W=1 (false_rev=0.013)`, `e2e_loc=0.391`, `e2e_mf1=0.320`, `exec_fb=0.850`, `rb_prec=1.000`, `diag_loc=0.548`, `diag_mf1=0.802`, `probes=5/10`
- **Seed 29**: `0.390 -> 0.435 (+0.045)`, `W->R=10, R->W=1 (false_rev=0.013)`, `e2e_loc=0.276`, `e2e_mf1=0.333`, `exec_fb=0.750`, `rb_prec=1.000`, `diag_loc=0.442`, `diag_mf1=0.784`, `probes=6/10`
- **Seed 43**: `0.355 -> 0.395 (+0.040)`, `W->R=11, R->W=3 (false_rev=0.042)`, `e2e_loc=0.456`, `e2e_mf1=0.264`, `exec_fb=0.550`, `rb_prec=1.000`, `diag_loc=0.516`, `diag_mf1=0.825`, `probes=6/10`

---

## 2. Controlled Ablation Ladder (`Seed 43`, `m15_3_unseen_200q.jsonl`)

| Variant | Key Change Added | E2E Pass1 -> Final (`Delta`) | `W->R / R->W` | E2E Loc Exact | E2E Macro-F1 | Rollback Prec | Diag Loc Exact | Diag Macro-F1 | Prefix Pres | Rep Ans | Probes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0_A4`** | M15.1 Review baseline | `0.120 -> 0.120 (+0.000)` | `0 / 0` | `0.000` | `0.011` | `1.000` | `n/a` | `n/a` | `n/a` | `n/a` | `2/10` |
| **`M15_2_B4`** | M15.2 Loc + CrossAttn + Guard | `0.135 -> 0.085 (-0.050)` | `0 / 10` | `0.115` | `0.005` | `0.111` | `0.021` | `0.007` | `0.496` | `0.117` | `3/10` |
| **`C1`** | `+StepAwareCausalLocalizer + Class-Balanced` | `0.405 -> 0.415 (+0.010)` | `2 / 0` | `0.279` | `0.227` | `0.029` | `0.452` | `0.733` | `0.915` | `0.456` | `5/10` |
| **`C2`** | `+Minimal Dep-Aware Repair & No RETAIN CE` | `0.370 -> 0.380 (+0.010)` | `2 / 0` | `0.301` | `0.224` | `0.150` | **`0.543`** | `0.760` | `0.889` | `0.417` | `4/10` |
| **`C3`** | `+Real Exec FB (32-d) + 800 Rollouts + 5-10 WM` | `0.360 -> 0.360 (+0.000)` | `1 / 1` | `0.323` | **`0.329`** | `0.000` | `0.463` | `0.817` | `0.911` | `0.439` | `5/10` |
| **`C4`** | **`+Verified-Only Rollback Guard + Dev-Calib tau`** | `0.355 -> 0.395 (+0.040)` | **`11 / 3`** | **`0.456`** | `0.264` | **`1.000`** | `0.516` | **`0.825`** | `0.904` | `0.356` | **`6/10`** |

**Causal Attribution from Ablations**:
- **`C1` alone** breaks the `NONE_VALID` collapse (`diag_macro_f1`: `0.007 -> 0.733`; `diag_loc`: `0.021 -> 0.452`; `prefix_pres`: `0.496 -> 0.915`), lifting `Pass-1` from `0.135` to `0.405` and `final` to `0.415`.
- **`C2`** pushes diagnostic localization (`0.452 -> 0.543`) and within-1 localization (`0.500 -> 0.601`), showing step-token structure + step-span cross-attention sharpens step attribution.
- **`C3`** integrates 800 real M15.2 Pass-1 rollouts + 32-d deterministic execution feedback, raising **E2E error-type macro-F1** (`0.224 -> 0.329`) and **diagnostic macro-F1** (`0.760 -> 0.817`), though without the strict rollback guard (`rb_prec=0.000`) Pass-2 gains were dampened (`delta=+0.000`).
- **`C4`** replaces the permissive rollback guard with `should_rollback_to_init_m15_3` + dev-calibrated `tau=0.35`, jumping **Rollback Guard Precision** (`0.000 -> 1.000`), **`W->R`** (`1 -> 11`), **E2E Loc Exact** (`0.323 -> 0.456`), and **`delta`** (`+0.000 -> +0.040` on seed 43; `+0.050` 3-seed mean).

---

## 3. Diagnostic 17-Class F1 Breakdown (`M15_3_C4-seed43` on `m15_3_unseen_200q`)

All **17/17** error classes achieved positive F1 (`macro_f1_all17 = 0.825` on seed 43, `0.8039 ± 0.0205` across 3 seeds vs `0.0068 ± 0.0001` for `M15_2_B4` where `12/17` classes were `0.000`):

- `1.0000`: `PERCENT_SCALE_ERROR`, `ORDER_OF_OPS_ERROR`, `DIVIDE_BY_ZERO_ERROR`, `OOB_REF_OR_INSUFFICIENT_OPS`, `PROBABILITY_BOUND_VIOLATION`, `COUNT_SIGN_VIOLATION`, `TOOL_TIMEOUT_OR_EMPTY`, `CONSTRAINT_OR_SCHEMA_MISMATCH` (`8` classes!)
- `0.80–0.90`: `UNIT_OR_RATE_MISMATCH (0.8571)`, `WRONG_OPERATOR (0.8456)`, `NEGATION_CONTRAST_ERROR (0.8125)`
- `0.65–0.80`: `EARLY_STOP_OR_MISSING_STEP (0.7692)`, `INTERMEDIATE_RES_REF_ERROR (0.7619)`, `UNGROUNDED_ABSTENTION_OR_MISSING_INFO (0.6667)`
- `0.38–0.50`: `WRONG_OPERAND_SLOT (0.5000)`, `MULTI_TURN_STALE_VALUE (0.4348)`, `NONE_VALID (0.3810)`

---

## 4. Non-Regression on Prior & Historical Suites (3-Seed / Seed 43)

| Suite | `B0_A4` | `M15_2_B4` | `M15_3_C4` | Notes |
|---|---:|---:|---:|---|
| `m15_2_unseen_200q` (3-seed final) | `0.1933 ± 0.0058` | `0.2067 ± 0.0144` | **`0.2050 ± 0.0050`** | Parity with `M15_2_B4` |
| `m15_1_unseen_200q` (3-seed final) | `0.1500 ± 0.0050` | `0.1533 ± 0.0076` | **`0.1917 ± 0.0076`** | **`+0.0384` over `M15_2_B4`** |
| `pt3_dev_200` (seed 43) | `1.0000` | `0.9900` | **`1.0000`** | Zero regression |
| `pt4_dev_200` (seed 43) | `1.0000` | `1.0000` | **`1.0000`** | Zero regression |
| `m15_unseen_40q` (seed 43) | `0.6500` | `0.6250` | **`0.6750`** | **`+0.0500` over `M15_2_B4`** |
| `unseen_60q` (seed 43) | `0.8667` | `0.8333` | `0.7833` | Modest drop from skipping E5 `op_loss` |
| `phase5_60q` E2E (seed 43) | `85.0%` | `85.0%` | **`85.0%`** | Exact parity (`C4_seed17=86.7%`) |
| `studio_4q` / `coref_swap_10q` / `diag8` | `4/4`, `10/10`, `7/8` | `4/4`, `10/10`, `8/8` | **`4/4`, `10/10`, `8/8`** | Exact parity |
| `bench_b` (30q) | `28/30` | `29/30` | `24/30` (`23,24,24`) | Minor E5 op drift (no `op_loss` replay) |
| Mean E2E latency (`m15_3_200q`) | `42.67 ms` | `37.46 ms` | `60.59 ms` | Within real-time budget |
