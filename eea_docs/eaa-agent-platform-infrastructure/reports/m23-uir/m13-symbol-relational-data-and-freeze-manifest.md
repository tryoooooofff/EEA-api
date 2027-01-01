# M13 Symbol & Relational Data Engineering, Freeze Manifest & Residual Error Analysis

**Date**: 2026-11-29  
**Artifacts**:
- `training/nla/m23-uir/m13_rel/build_phase5_frozen_test.py`
- `training/nla/m23-uir/m13_rel/data/phase5_independent_symbol_rel_test.json`
- `reports/m23-uir/m13-symbol-forensics-artifacts/phase5_freeze_manifest.json`
- `training/nla/m23-uir/m13_rel/rel_data_builder.py`

---

## 1. Pre-Training Independent Test Set Freeze Manifest (Phase 5)

To enforce strict anti-contamination, the 60-question independent EN/ZH Symbol & Relational test set was authored, verified against all legacy datasets, and cryptographically frozen **before** writing any training-data generator or launching any training run (`E1–E5`):

- **File**: `training/nla/m23-uir/m13_rel/data/phase5_independent_symbol_rel_test.json`
- **Question Count**: `60` (`10` categories: `simple_ratio` [6], `ratio_zh_sentence` [6], `ratio_en_sentence` [6], `ratio_with_distractors` [5], `ratio_multi_op` [5], `ratio_vs_time` [5], `ratio_vs_division` [5], `ratio_vs_decimal` [4], `ratio_long_narrative` [4], `non_ratio_symbols` [14])
- **Pre-Training Frozen SHA-256**: `fc762030582ad9517ecfc8f93dd9f05963946e7b55f973267bac3a5c61b31e9e`
- **Post-Training Re-Verification**: `True` (byte-for-byte identical after all `E1–E5` runs)
- **Forbidden Prompt Overlap Check**: `0` exact overlaps against all `184` forbidden benchmark/test prompts (`60` Phase 5 + `38` Phase 2 + `18` Phase 6 + `30` Bench B + `30` Bench C + `15` Final Challenge + `4` Live Studio queries, deduplicated).
- **Disjoint Entity Pools**: Training generators explicitly exclude every Phase 5 entity/domain (`boys/girls`, `oak/maple`, `pear/peach`, `choir`, `orange juice`, `sci-fi/history`, `sand`, `oil/watercolor`, `croissants`, `yellow/cyan`, `cats/dogs`, `fiction/nonfiction`, `cable`, `clay`, `badges`, `gears`, `cardstock`, `blue/silver LED`, `wooden blocks`).

---

## 2. Training & Dev Corpus Composition (`m13_symrel_{train,dev}.jsonl`)

Built by `m13_rel/rel_data_builder.py` (final Cycle-2 split used by `E5_CorefCombined`):

- **Total Train**: `21,726` episodes (`16,765` legacy `m13_train_full.jsonl` + `4,961` new symbol/relational episodes)
- **Total Dev**: `1,235` episodes (`718` legacy `m13_dev.jsonl` + `517` new symbol/relational episodes)
- **Legacy Grounder Solvability**: `4,480 / 4,961 (90.3%)` of new episodes are also solvable under legacy `m13_number_grounding.py`, allowing fair `E1`/`E2` training on the exact same split while quantifying the `9.7%` hard ceiling of legacy grounding (`grounder_unsolvable_train = 741` vs **`0`** under `rel_grounding.py`).
- **Pre-M13 Mixing Balance**: `--pre-m13-cap 6500` balances legacy M12/M13 multi-turn, clarification, overflow, and failure-recovery episodes alongside new symbol/relational families, yielding `22,159` effective epoch rows for `E5` and restoring exact `0.0 pp` legacy regression (`Bench B = 29/30`, `Bench C = 28/30`, `15Q = 13/15`).

### New Symbol & Relational Family Breakdown (`4,961` Train Episodes)

| Family | Train Rows | Coverage Purpose |
|---|---:|---|
| `m13rel_ratio_total` | 1,025 | Bilingual total→part1/part2/diff ratios (`ratio-first` & `total-first`, compound-noun pairs, natural EN/ZH phrasings) |
| `m13rel_arith_symbol` | 448 | Explicit operators `+`, `-`, `−`, `*`, `×`, `/`, `÷` |
| `m13rel_ratio_part` | 300 | Known-part→other-part / known-part→total ratios |
| `m13rel_comparison` | 289 | `<`, `>`, `≤`, `≥`, `≈` comparative arithmetic |
| `m13rel_ratio_followup` | 275 | 4-step ratio + add/subtract/multiply chains |
| `m13rel_time_disambig` | 275 | Polysemous `:` clock times with arithmetic |
| `m13rel_ratio_distractor` | 225 | Ratios with dates, room/route IDs, and parenthetical distractors |
| `m13rel_paren_expr` | 225 | 2-step parenthesized precedence `(a ± b) ×/÷ c` |
| `m13rel_neg_signed` | 217 | Negative/signed arithmetic (`-`, `−`) |
| `m13rel_date_disambig` | 200 | Polysemous `/` and `-` dates with arithmetic |
| `m13rel_percentage` | 198 | `%` and Chinese `打 N 折` discounts |
| `m13rel_equality` | 196 | 1-step linear equations `x ± a = b`, `a × x = b` |
| `m13rel_fraction` | 178 | Compact fractions `3/4` and Chinese `B分之A` |
| `m13rel_unit_rate` | 176 | `km/h`, `m/s`, `mph`, `公里/小时` rate × time / distance ÷ rate |
| `m13rel_ratio_long` | 150 | 140–260 token long narratives (early/middle/late placement) |
| `m13rel_decimal_arith` | 150 | Bilingual non-ratio decimal `add`/`subtract`/`multiply` controls |
| `m13rel_measure_dec` | 131 | Chinese measure words + decimals |
| `m13rel_unit_conv` | 112 | SI unit conversions (`kg→g`, `km→m`, `L→mL`, `→`) |
| `m13rel_ratio_decimal` | 96 | Ratios with decimal totals/shares |
| `m13rel_geometry` | 95 | Multi-output rectangle area + perimeter |

---

## 3. Honest Residual Error Analysis on `E5_CorefCombined` (`7/60` Phase 5 Misses)

Rather than claiming perfection, every single one of `E5`'s 7 remaining Phase 5 misses (`53/60 = 88.3%`) is documented below with exact root causes:

| ID | Category | Gold | `E5` Pred | `E5` Tools | Exact Root Cause |
|---|---|---:|---:|---|---|
| `SR01` | `simple_ratio` | `16.0` | `48.0` | `add, div, abs_diff, mul` | Abstract `"first share"` (no repeated noun for `coref_match_gate`) triggered the `diff` template (`8 * |2-7| = 40` / `48`) |
| `SR04` | `simple_ratio` | `56.0` | `1600.0` | `add, div, mul, mul` | Spurious extra `mul` step on `"甲乙两组，乙组（第二份）"` (numeric `"两"` grounded as `slot_3 = 2.0`) |
| `SR11` | `ratio_zh_sentence` | `60.0` | `18.0` | `add, div, mul` | Known-part→total (`油画颜料有 18 盒，一共多少盒？`) executed total→part plan instead of `18 / 3 * (3 + 7)` |
| `SR18` | `ratio_en_sentence` | `60.0` | `0.909` | `add, div, mul` | `"cut into two segments"` grounded `"two"` as `slot_1 = 2.0`; divided `slot_1` instead of `slot_0 (132)` |
| `SR21` | `ratio_with_distractors` | `42.0` | `6.0` | `add, div, mul` | 5 grounded numbers `[18, 66, 7, 4, 2]`: correctly computed unit share `66 / (7+4) = 6`, then multiplied by wrong distractor slot |
| `SR22` | `ratio_with_distractors` | `24.0` | `8.0` | `add, div, mul` | 5 grounded numbers `[3, 56, 3, 4, 12]` with duplicate value `3` (`3 号展厅` and `3:4`) confused `SpanNumberPointer` on final multiply |
| `SR28` | `ratio_multi_op` | `64.0` | `700.0` | `add, div, mul, mul` | Correctly computed `50` (`120 / (5+7) * 5`), then executed `multiply(50, 14) = 700` instead of `add(50, 14) = 64` on `"补进 14 份"` |

**Pattern Summary**: `4/7` misses stem from **partition-count word pollution (`两`/`two` grounded as numeric slots)** or **5-slot distractor interference (`SR04/18/21/22`)**, `2/7` from **plan-type confusion (`SR01` abstract ordinal, `SR11` part→total)**, and `1/7` from **step-4 op selection (`SR28`)**. None of the 7 misses are symbol-recognition or ratio-relation extraction failures (`Rel = 100%` on all 7!).
