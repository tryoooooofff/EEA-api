# M15.14 Phase 2 — Paired Transition, Statistical & Module Ablation Report

**Date:** `2026-12-06`  
**Artifacts:** `paired_transition_results.json`, `module_ablation_results.json`

---

## 1. Per-Question Paired Transition Matrix (`M15_5` $\rightarrow$ `+A` $\rightarrow$ `+AB` $\rightarrow$ `+ABC` $\rightarrow$ `+ABCD` $\rightarrow$ `+ABCDE` $\rightarrow$ `+ABCDEF`)

Aggregate accuracy hid severe paired regressions inside `+ABCD`. Full per-question comparison reveals exact repairs ($0\rightarrow 1$), regressions ($1\rightarrow 0$), retentions ($1\rightarrow 1$), and exact McNemar / Holm-Bonferroni significance:

### 1.1 Overall Baseline-to-Full (`M15_5` $\rightarrow$ `Full_ABCDEF`)

| Dataset ($N$) | `M15_5` (95% Wilson CI) | `Full_ABCDEF` (95% Wilson CI) | Repairs | Regressions | Retention | Net Gain | Paired Boot 95% CI | McNemar $p$ (Holm $p$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `m15_13_dev_22` (`22`) | `0.2727` `[0.1315, 0.4815]` | `0.5000` `[0.3072, 0.6928]` | `8` | `3` (`50.0%` of base ok) | `3` | `+5` | `[-0.0909, +0.5000]` | `0.2266` (`1.0000`) |
| `m15_13_diag_22` (`22`) | `0.1818` `[0.0731, 0.3852]` | `0.7273` `[0.5185, 0.8685]` | `12` | **`0`** (`0.0%`) | `4` | **`+12`** | `[+0.3182, +0.7273]` | **`0.000488`** (**`0.0034`**) |
| `m15_8_dev_80q` (`80`) | `0.1125` `[0.0604, 0.2000]` | `0.1875` `[0.1171, 0.2866]` | `10` | `4` (`44.4%` of base ok) | `5` | `+6` | `[-0.0125, +0.1500]` | `0.1796` (`1.0000`) |
| `m15_8_blind_250q` (`250`) | `0.1000` `[0.0687, 0.1435]` | `0.1520` `[0.1128, 0.2017]` | `30` | **`17`** (**`68.0%`** of base ok) | `8` | `+13` | `[+0.0040, +0.0960]` | `0.0789` (`0.4736`) |

### 1.2 Stepwise Adjacent Transitions (`m15_8_blind_250q`, $N=250$)

| Transition | Base $\rightarrow$ New | Repairs | Regressions | Net Gain | McNemar $p$ (Holm) | Regression Failure Categories |
|---|---|---:|---:|---:|---:|---|
| `M15_5 -> +A` | `0.1000 -> 0.1480` | **`12`** | **`0`** | **`+12`** | **`0.000488`** (**`0.0034`**) | None |
| `+A -> +AB` | `0.1480 -> 0.1480` | `0` | `0` | `0` | `1.0000` (`1.0000`) | None |
| `+AB -> +ABC` | `0.1480 -> 0.1440` | `3` | `4` | `-1` | `1.0000` (`1.0000`) | `wrong_value: 4` |
| `+ABC -> +ABCD` | `0.1440 -> 0.1520` | `18` | **`16`** | `+2` | `0.8642` (`1.0000`) | `goal_count_mismatch: 11`, `wrong_value: 4`, `execution_failed: 1` |
| `+ABCD -> +ABCDE` | `0.1520 -> 0.1520` | `0` | `0` | `0` | `1.0000` (`1.0000`) | None |
| `+ABCDE -> +ABCDEF` | `0.1520 -> 0.1520` | `0` | `0` | `0` | `1.0000` (`1.0000`) | None |

### 1.3 Contrastive Pairs (`400` Pairs, `M15_5` $\rightarrow$ `Full_ABCDEF`)

| Contrast Type (`n=100` each) | `M15_5` | `Full_ABCDEF` | Repairs | Regressions | Retention | McNemar $p$ |
|---|---:|---:|---:|---:|---:|---:|
| `entity_binding` | `0.00` | **`1.00`** | `100` | `0` | `0` | `<1e-6` |
| `cond_polarity` | `0.00` | `0.34` | `34` | `0` | `0` | `<1e-6` |
| `output_selection` | `0.00` | `0.34` | `34` | `0` | `0` | `<1e-6` |
| `seq_vs_indep` | **`1.00`** | `0.67` | `0` | **`33`** | `67` | `<1e-6` |

---

## 2. Key Findings from Paired & LOO Ablation Analysis (`module_ablation_results.json`)

1. **Why `+ABCD` Caused `17` Regressions on `Blind250`:**
   - `+A`, `+AB`, and `+ABC` fall back to `m15_5_runtime.run_nla` when their specialized patterns do not fire, preserving all `25` of `M15_5`'s original successes (`0` regressions in `+A` and `+AB`).
   - Replacing `M15_5` wholesale with `build_candidate_semantic_ir` (`+ABCD`) repaired `18` single/conditional/clarify problems (`+18`), **but regressed `16` multi-clause M15.8 prompts** (`11` `goal_count_mismatch`, `4` `wrong_value`, `1` `execution_failed`) that `M15_5` solved correctly.
2. **Leave-One-Out (LOO) Module Contribution Ranking:**
   - **#1 Module A (`ABCDEF_no_A`):** Removing A drops `Blind250` `0.1520 -> 0.1000` (`-13`), `Dev80` `0.1875 -> 0.1375` (`-4`), `Diag22` `0.7273 -> 0.5455` (`-4`), and collapses `Contrastive400` `entity_binding` from **`1.00 -> 0.00`**.
   - **#2 Module C (`ABCDEF_no_C`):** Removing C drops `Blind250` `0.1520 -> 0.1040` (`-12`), `Diag22` `0.7273 -> 0.4545` (`-6`), `Dev22` `0.5000 -> 0.3636` (`-3`), and collapses `cond_polarity` (`0.34 -> 0.00`).
   - **#3 Module B (`ABCDEF_no_B`):** Essential jointly with A on `entity_binding` (`1.00 -> 0.00`) and `+1` on `Diag22`.
   - **#4 Module D (`ABCDEF_no_D`):** Essential for `output_selection` (`0.34 -> 0.00`) and `seq_vs_indep` (`0.67 -> 0.00`), `+1` on `Diag22`/`Dev80`, yet its integration wrapper triggers the `16` regressions on `Blind250`.
   - **#5 Module E (`ABCDEF_no_E` vs `ABCDEF`):** `+1` on `Dev80` (`0.1750 -> 0.1875`), `0` elsewhere.
   - **#6 Module F (`ABCDE_no_F` vs `ABCDEF`):** **`0` net difference on every dataset** (`0` repairs, `0` regressions) due to the Phase 1 stale-issue-list bug and absence of non-clarify semantic repair rules.
3. **Practical vs Statistical Significance:**
   - Only **`M15_5 -> +A` on `Blind250`** (`p=0.000488`, Holm `0.0034`) and **`M15_5 -> Full` on `Diag22`** (`p=0.000488`, Holm `0.0034`) reach Holm-Bonferroni significance on overall accuracy. `M15_5 -> Full` on `Blind250` (`p=0.0789`, Holm `0.4736`) is **not** statistically significant due to the `17` regressions!
