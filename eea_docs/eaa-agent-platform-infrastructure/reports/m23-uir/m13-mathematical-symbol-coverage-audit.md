# M13 Mathematical Symbol & Operator Coverage Audit (Phase 2)

**Date**: 2026-11-29  
**Audit Harness**: `training/nla/m23-uir/diagnostics/m13_symbol_forensics.py`  
**Artifacts**:
- `reports/m23-uir/m13-symbol-forensics-artifacts/phase2_symbol_audit.json`
- `reports/m23-uir/m13-symbol-forensics-artifacts/phase1_exact_repro_trace.json` (`corpus_symbol_stats`)
- `reports/m23-uir/m13-symbol-forensics-artifacts/full_ablation_final.json`

---

## 1. Training Corpus (`m13_train_full.jsonl`, `16,765` rows) Dead-Symbol Audit

Auditing every mathematical symbol in `E0`'s `T4_hybrid_subword_byte` vocabulary (`1,880` tokens) against the actual `m13_train_full.jsonl` training corpus exposed massive silent vocabulary starvation:

- **Total dead/unseen vocabulary tokens**: **`699 / 1,880 (37.18%)`** received **zero gradient updates** during M13 training (mean embedding L2 norm `8.9287` vs theoretical random init `sqrt(80) = 8.9443`).
- **Symbol-by-symbol corpus telemetry (`E0` `T4` vs `E5` `T5`)**:

| Symbol | In `T4`? | `T4` ID | Raw Char Freq (`m13_train_full`) | `T4` Token Freq (Post-Grounding) | Receives Update in `E0`? | `T5` Status | Root Cause in `E0` |
|---|:---:|---:|---:|---:|:---:|---|---|
| `:` | Yes | 31 | 2,577 | 2,577 | Yes (prose only) | Atomic (`T5`) | `0` ratio rows; `100%` header/prose delimiter |
| `：` | Yes | 48 | 1,327 | 1,327 | Yes (prose only) | Atomic (`T5`) | `0` ratio rows; `100%` prose delimiter |
| `/` | Yes | 644 | 25 | **0** | **NO** | Atomic (`T5`) | Swallowed inside `<num_k>` by fraction parser (`3/4`) — token `644` NEVER updated! |
| `÷` | Yes | 598 | 24 | 24 | Weak | Atomic (`T5`) | Only 24 rows total |
| `×` | Yes | 942 | **0** | **0** | **NO** | Atomic (`T5`) | Never appeared in training corpus! |
| `*` | Yes | 493 | 44 | 44 | Weak | Atomic (`T5`) | Sparse (`0.26%` of rows) |
| `+` | Yes | 940 | **0** | **0** | **NO** | Atomic (`T5`) | Never appeared in training corpus! |
| `-` | Yes | 58 | 1,119 | 963 | Yes (hyphen/sub) | Atomic (`T5`) | Mostly hyphenation/dates |
| `−` (U+2212) | **NO** | — | **0** | **0** | **NO** | **Added Atomic (`T5`)** | Shattered into 3 UTF-8 bytes `<b_e2><b_88><b_92>` |
| `=` | Yes | 941 | **0** | **0** | **NO** | Atomic (`T5`) | Never appeared in training corpus! |
| `%` | Yes | 939 | 223 | **0** | **NO** | Atomic (`T5`) | Swallowed inside `<num_k>` by percentage regex — token `939` NEVER updated! |
| `<` / `>` | Yes | 1037/1038 | 201 / 201 | 201 / 201 | Yes (tags only) | Atomic (`T5`) | Appeared ONLY inside synthetic tags, not numeric inequality expressions |
| `≤` / `≥` / `≈` | **NO** | — | **0** | **0** | **NO** | **Added Atomic (`T5`)** | Shattered into 3 UTF-8 bytes each |
| `→` | **NO** | — | **0** | **0** | **NO** | **Added Atomic (`T5`)** | Shattered into `<b_e2><b_86><b_92>` |
| `(` / `)` | Yes | 347/348 | 177 / 177 | 177 / 177 | Weak | Atomic (`T5`) | Parenthesized expressions underrepresented |
| `比` | Yes | 580 | 51 | 51 | Confounded | Atomic (`T5`) | 100% subtraction (`A比B多/少`), `0%` ratio |

**Critical Discovery — Grounding-Induced Token Starvation**: Even when raw text contained `/` (`25` rows) and `%` (`223` rows), `m13_number_grounding.py` replaced the entire span (`3/4`, `20%`) with `<num_k>` before tokenization, driving token-ID frequency for `/` (`id=644`) and `%` (`id=939`) to **literally `0`** in training! In `T5_symbol_preserving` + `rel_grounding.py`, numeric spans preserve explicit contextual markers (e.g., `%`, `/`, `km/h`, `:`) while keeping exact normalized values in grounded slots.

---

## 2. Systematic 38-Probe Symbol Audit (`E0` Frozen vs `E1–E5`)

The Phase 2 diagnostic suite tests 38 controlled EN/ZH probes spanning all major mathematical symbols, polysemous delimiters, parentheses, equations, comparisons, unit operators, and lexical ratio words.

### 2.1 Overall Progression Across Models

| Model | Tokenizer | Rel Grounding | Phase 2 Exact (38 probes) | Delta vs `E0` |
|---|---|:---:|---:|---:|
| `E0_FrozenM13Flash` | `T4` (1,880) | No | **`9 / 38 (23.7%)`** (`Compact: 8/38`) | baseline |
| `E1_SymTokOnly` | `T5` (2,172) | No | `29 / 38 (76.3%)` | `+52.6 pp` |
| `E2_RelSupOnly` | `T4` (1,880) | No | `30 / 38 (78.9%)` | `+55.2 pp` |
| `E3_RelGroundOnly` | `T4` (1,880) | Yes | `35 / 38 (92.1%)` | `+68.4 pp` |
| `E4_Combined` | `T5` (2,172) | Yes | `35 / 38 (92.1%)` | `+68.4 pp` |
| **`E5_CorefCombined`** | **`T5` (2,172)** | **Yes** | **`36 / 38 (94.7%)`** | **`+71.0 pp`** |

### 2.2 Per-Symbol Behavior (`E0` vs `E5_CorefCombined`)

- **Polysemous `:` / `：` (ratio vs time vs header punctuation)**:
  - `E0`: `0/6` on ratios; confused `8:30` time tokens (`[8, 30]` polluted grounded slots!).
  - `E5`: **`5/6`** (all EN/ZH ratio and header-colon probes pass; single miss `S03_colon_time_zh`: `"会议 9:30 开始，10:15 结束，如果每分钟写 20 字..."` where `9:30`/`10:15` temporal span arithmetic is an open duration-arithmetic item).
- **Explicit Arithmetic Operators (`+`, `-`, `−`, `*`, `×`, `/`, `÷`)**:
  - `E0`: Failed `84 / 7` because `m13_number_grounding.py` greedily parsed `84 / 7` as a single fraction `12.0`, leaving only 1 operand (`[12.0]`) and causing `missing_info`! Failed `+`, `×`, `−` (dead/OOV embeddings).
  - `E5`: **`100%` PASS** across `+`, `-`, `−`, `*`, `×`, `/`, `÷`, plus space-separated division `84 / 7 = 12` cleanly disambiguated from compact fractions `3/4 = 0.75`.
- **Parentheses `(a + b) × c`, Equations `x + 15 = 42`, Percentages `25%`, Fractions `3/4` / `五分之二`, Unit Rates `60 km/h`, Unit Arrows `2.5 千克 → 克`**:
  - `E0`: Collapsed to `0%–25%` across these groups.
  - `E5`: **`100%` PASS** across parentheses, equations, percentages, fractions, unit rates, and unit arrows.
- **Comparisons (`<`, `>`, `≤`, `≥`, `≈`)**:
  - `E0`: `1/5`.
  - `E5`: **`4/5`** (single miss `S26_gt_en`: `"If 42 > 29, how much larger is 42 than 29?"` predicted `42.0` instead of `13.0`, returning the larger operand rather than the difference).

---

## 3. Conclusion of Phase 2

Frozen M13 (`E0`) did not suffer from an isolated `:` bug — it suffered from a **broad mathematical symbol collapse (`9/38 = 23.7%`)** driven by zero-frequency operator tokens (`+, ×, =, /, %`), OOV Unicode math operators (`−, ≤, ≥, ≈, →`), and destructive pre-tokenization grounding. Fixing tokenizer coverage (`T5`), symbol-aware relational grounding (`rel_grounding`), and balanced symbolic training raises Phase 2 accuracy from **`23.7%` → `94.7%` (`36/38`)**, with only two honest, well-characterized residual edge cases (`S03` clock-duration subtraction and `S26` `>` difference wording).
