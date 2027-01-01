# NLA M13 — Complete Controlled Experiment Matrix & Multi-Seed Verification (`m13-experiment-matrix-and-ablation-report.md`)

**Evaluation Protocol & Contamination Controls:**
- Zero exact overlap verified programmatically (`m13_data_manifest.json`: `exact_overlap_with_q15_or_frozen_acc_or_benchBC = 0`).
- **Benchmark B (30 prompts)**, **Semantic Contrast Pairs (12 EN + 12 ZH)**, and **Retired M12 15Q (diagnostic regression only)** guided controlled experiments `E1`–`E7` across 4 failure-driven discovery cycles.
- **Benchmark C (30 strictly held-out acceptance prompts)** remained **completely untouched** through `E1`–`E7` and was evaluated **ONCE ONLY** after all 6 final `E8` checkpoints were frozen!
- **Benchmark D (Historical Regression — ALL 835 `m12_acceptance` + ALL 894 `s6_acceptance` + ALL 350 `stage5_natural` = 2,079 raw strings, zero oracle hints)** was run apples-to-apples for both frozen M12 (`E0`) and all 6 frozen `E8` checkpoints.

---

## 1. Controlled Ablation Ladder (`E0`–`E7`, Seed 29)

| Exp ID | Arch / Tokenizer / Key Change | Bench B (30) | Contrast (12) | Ret15Q (diag) | `M12_ACC` | `S6_ACC` | `S5_NAT` | Bench C (30) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `E0_M12_FlashA_s29` | Frozen M12 (`FlashA`, `T0`, 48-tok) | `3/30 (10.0%)` | `4/12` | `2/15` | `65.75%*` | `62.98%*` | `60.57%*` | `7/30 (23.3%)` |
| `E1_packed512_uni_legacy` | PackedUni / `T4` (legacy data only) | `5/30 (16.7%)` | `0/12` | `0/15` | `17.3%` | `40.0%` | `47.3%` | UNTOUCHED |
| `E2c_tok_T3_byte` | PackedUni / `T3_byte` (`V=527`) | `22/30 (73.3%)` | `11/12` | `2/15` | `28.7%` | `45.3%` | `57.3%` | UNTOUCHED |
| `E2d_tok_T4_hybrid` | PackedUni / `T4_hybrid` (`V=1,828`) | `22/30 (73.3%)` | `12/12` | `2/15` | `30.7%` | `51.3%` | `56.7%` | UNTOUCHED |
| `E2a_tok_T1_char` | PackedUni / `T1_char` (`V=1,201`) | `25/30 (83.3%)` | `12/12` | `2/15` | `34.7%` | `57.3%` | `60.0%` | UNTOUCHED |
| `E2b_tok_T2_bpe` | PackedUni / `T2_bpe` (`V=1,270`) | `26/30 (86.7%)` | `12/12` | `2/15` | `38.0%` | `46.7%` | `49.3%` | UNTOUCHED |
| `E3a_biattn_noptr` | `M13BiAttn_NoPtr` / `T2` + Dropout | `27/30 (90.0%)` | `12/12` | `2/15` | `50.0%` | `66.0%` | `59.3%` | UNTOUCHED |
| `E3b_biattn_ptr_indexed` | `M13BiAttnFlash` + Span Pointer / `T2` | `27/30 (90.0%)` | `12/12` | `3/15` | `56.0%` | `65.3%` | `60.0%` | UNTOUCHED |
| `E7_cycle2_full` | Full 12.6k legacy + M13 curr / `T2` (12 ep) | `28/30 (93.3%)` | `12/12` | `3/15` | `66.7%` | `68.7%` | `69.0%` | UNTOUCHED |
| `E4_ablation_no_wm_gate` | Same ckpt as `E7_cycle2`, **WM + Gate OFF** | **`21/30 (70.0%)`** | `12/12` | `3/15` | `62.0%` | `58.3%` | `69.0%` | UNTOUCHED |
| `E5_ablation_no_consistency` | Same ckpt as `E7_cycle2`, **Consist. OFF** | `28/30 (93.3%)` | `12/12` | `3/15` | `66.0%` | `68.7%` | `69.0%` | UNTOUCHED |
| `E7_cycle3_T4_weighted` | `T4_hybrid` + `exec_loss_scale=2.5` (dev `0.047`) | **`29/30 (96.7%)`** | `12/12` | `3/15` | `66.7%` | **`75.7%`** | `66.7%` | UNTOUCHED |
| `E7_cycle4_regularized` | `+ token_dropout=0.08` + Cycle 4 curr | `28/30 (93.3%)` | `12/12` | **`6/15`** | **`73.0%`** | `73.0%` | **`72.3%`** | UNTOUCHED |

*\*Frozen M12 `E0` Benchmark D values are full-split raw-string scores (`835`/`894`/`350`); `E1`–`E7` development sweeps used deterministic `150`–`300`-row even-stride samples; `E8` below uses **full splits (`835`/`894`/`350`)**.*

---

## 2. Final `E8` 3-Seed Verification (`seeds 17, 29, 43`) — Strictly Held-Out Benchmark C + Full Benchmark D

All 6 checkpoints trained for 12 epochs (`64→128→256→384→512`), `T4_hybrid_subword_byte` (`V=1,880`), `consistency_weight=0.25`, `label_smoothing=0.01`, `exec_loss_scale=2.5`, `token_dropout=0.08`, full legacy + `2×` M13 curriculum (`20,476` train episodes, `687` dev).

| Model & Seed | Params | **Bench C (Held-Out 30)** | Bench C OOV / Disag. | Bench B (30) | Contrast (12) | Ret15Q (15) | **Full `M12_ACC` (835)** | **Full `S6_ACC` (894)** | **Full `S5_NAT` (350)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen M12 `FlashA_s29` (`E0`) | `1.05M` | `7/30 (23.3%)` | `~26%` / high | `3/30 (10.0%)` | `4/12` | `2/15` | `65.75%` | `62.98%` | `60.57%` |
| `E8_M13BiAttnFlash` seed 17 | `1,288,729` | **`28/30 (93.33%)`** | `0.0%` / `0/0` | `29/30 (96.7%)` | `12/12` | `9/15` | `71.02%` | `61.74%` | `69.43%` |
| `E8_M13BiAttnFlash` seed 29 | `1,288,729` | **`28/30 (93.33%)`** | `0.0%` / `0/0` | `28/30 (93.3%)` | `12/12` | `6/15` | `74.01%` | **`69.57%`** | **`72.86%`** |
| **`E8_M13BiAttnFlash` seed 43 (Winner)** | **`1,288,729`** | **`28/30 (93.33%)`** | **`0.0%` / `0/0`** | **`29/30 (96.7%)`** | **`12/12`** | **`10/15`** | **`78.20%`** | `62.19%` | **`72.86%`** |
| **`M13BiAttnFlash` 3-Seed Mean ± SD** | `1.29M` | **`93.33% ± 0.00%`** | **`0.0%` / `0`** | **`95.56% ± 1.57%`** | **`100.0%`** | **`8.33/15`** | **`74.41%`** | **`64.50%`** | **`71.72%`** |
| `E8_M13BiAttnCompact` seed 17 | `530,425` | `27/30 (90.00%)` | `0.0%` / `0/0` | `27/30 (90.0%)` | `12/12` | `7/15` | `70.78%` | `61.63%` | `72.00%` |
| **`E8_M13BiAttnCompact` seed 29 (Compact Winner)** | **`530,425`** | **`29/30 (96.67%)`** | **`0.0%` / `0/0`** | **`28/30 (93.3%)`** | **`12/12`** | **`9/15`** | `65.27%` | **`70.25%`** | `60.86%` |
| `E8_M13BiAttnCompact` seed 43 | `530,425` | `28/30 (93.33%)` | `0.0%` / `0/0` | `28/30 (93.3%)` | `12/12` | `6/15` | `70.30%` | `67.23%` | `70.29%` |
| **`M13BiAttnCompact` 3-Seed Mean ± SD** | `530K` | **`93.33% ± 2.72%`** | **`0.0%` / `0`** | **`92.22% ± 1.57%`** | **`100.0%`** | **`7.33/15`** | **`68.78%`** | **`66.37%`** | **`67.72%`** |

*Note on `B30`/`C30`: Both prompts exceed 512 tokens (`645` tokens under `T4`), so every `E8` model intentionally rejected them with explicit `status="input_overflow"` (zero silent truncation). On all `<=512`-token prompts in Benchmark C, `M13BiAttnCompact seed 29` scored **29/29 (100.0%)** and `M13BiAttnFlash` scored **28/29 (96.55%)** across all 3 seeds.*
