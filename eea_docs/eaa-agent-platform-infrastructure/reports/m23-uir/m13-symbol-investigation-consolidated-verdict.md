# P0 Investigation Consolidated Verdict — M13 Mathematical Symbol & Relational Understanding

**Date**: 2026-11-29  
**Branch**: `arena/45f74588-eea`  
**Status**: **INVESTIGATION COMPLETE & ROOT-CAUSE VERIFIED — `E5_CorefCombined` READY FOR CANDIDATE PROMOTION**

---

## 1. Executive Verdict

The live EAA Studio failure of frozen M13 (`E0`) on `"班级里男生与女生人数比为 3:5，全班共 40 人，男生有多少人？"` (`-40` vs gold `15`) was **NOT** an isolated bug in `:` handling. White-box forensics across Phases 1, 2, and 6 proved a **four-layer systemic failure** spanning tokenizer coverage, numeric grounding, relational representation, and training data distribution:

1. **Data Starvation & Semantic Confounding**: `m13_train_full.jsonl` (`16,765` rows) contained **`0` ratio examples (`\d[:：]\d`)**, **`699/1,880 (37.2%)` dead vocabulary tokens** at `freq=0` (including `+`, `×`, `=`, `/`, `%`), and `51` occurrences of `比` **100% confounded with subtraction**.
2. **Tokenizer Fragmentation (`T4`)**: `T4` lacked Unicode math operators (`−, ≤, ≥, ≈, →`) and shattered common Chinese nouns (`男生/女生/级`) into 3-byte UTF-8 fallbacks (`45` tokens vs `31`), causing `:` (`pos=24`, `id=31`) to receive **`0.19%` mean attention**.
3. **Isolated Numeric Grounding & 6 Parsing Bugs**: Frozen `m13_number_grounding.py` emitted unlinked numeric slots (`semantic_role='unknown'`, zero relation edges) and contained 6 deterministic parsing bugs (`千` in `千克`, `一<clf>` ordinals, date/time slot pollution, unparsed Chinese fractions/discounts, `84 / 7` collapsed to fraction `12.0`, dropped unary minus).
4. **Missing Relational & Entity-Coreference Architecture**: `PackedBiGRUMultiAttnEncoder` + `SpanNumberPointer` lacked directed slot-graph message passing (`ratio_left` vs `ratio_right`) and lacked a vocabulary-agnostic mechanism to resolve unseen queried entities (`男生` vs `女生`, `cats` vs `dogs`, `科幻书` vs `历史书`) back to their setup positions.

---

## 2. Headline End-to-End Verification (`E0` Frozen M13 Flash vs `E5_CorefCombined`)

| Evaluation Suite | `E0` Frozen M13 Flash (`1.29M`) | `E4` Combined (`1.63M`) | **`E5` CorefCombined (`1.67M`)** | Net Improvement (`E5` vs `E0`) |
|---|---:|---:|---:|---:|
| **Phase 5 Frozen Independent Test (60Q, SHA-256 frozen pre-train)** | **`4/60 (6.7%)`** | `43/60 (71.7%)` | **`53/60 (88.3%)`** | **`+81.6 pp` (`13.25×`)** |
| — Phase 5 Relation Extraction | `0.0%` | `93.3%` | **`93.3%`** | **`+93.3 pp`** |
| — Phase 5 Contextual Symbol Meaning | `0.0%` | `91.7%` | **`91.7%`** | **`+91.7 pp`** |
| — Phase 5 Operand Binding | `36.7%` | `98.3%` | **`98.3%`** | **`+61.6 pp`** |
| — Phase 5 Operation Selection | `11.7%` | `81.7%` | **`95.0%`** | **`+83.3 pp`** |
| **Live Studio Failure Repros (4Q)** | **`0/4 (0.0%)`** | `3/4 (75.0%)` | **`4/4 (100.0%)`** | **`+100.0 pp`** |
| **Phase 2 Symbol Coverage Audit (38Q)** | **`9/38 (23.7%)`** | `35/38 (92.1%)` | **`36/38 (94.7%)`** | **`+71.0 pp`** |
| **Phase 6 Broader Comprehension Audit (18Q, 9 cats)** | **`4/18 (22.2%)`** | `16/18 (88.9%)` | **`18/18 (100.0%)`** | **`+77.8 pp`** |
| **Zero-Shot Counterfactual Entity Swaps (10Q, EN/ZH/OOV)** | `0/10 (0.0%)` | `5/10 (50.0%)` | **`10/10 (100.0%)`** | **`+100.0 pp`** |
| **Legacy Bench B (30Q)** | `29/30 (96.7%)` | `28/30 (93.3%)` | **`29/30 (96.7%)`** | **`0.0 pp` (ZERO REGRESSION)** |
| **Legacy Bench C (30Q)** | `28/30 (93.3%)` | `28/30 (93.3%)` | **`28/30 (93.3%)`** | **`0.0 pp` (ZERO REGRESSION)** |
| **Legacy 15Q Final Challenge** | `13/15 (86.7%)` | `12/15 (80.0%)` | **`13/15 (86.7%)`** | **`0.0 pp` (ZERO REGRESSION)** |

---

## 3. Side-by-Side Trace of the Original `3:5` Studio Query

| Property | `E0` Frozen M13 Flash | `E4_Combined` (Cycle 1) | **`E5_CorefCombined` (Cycle 2 Final)** |
|---|---|---|---|
| Tokens (`len`) | 45 (`15` UTF-8 bytes) | 31 (`0` bytes) | **31 (`0` bytes)** |
| Relation Edge | None | `(0,1): ratio ':'` | **`(0,1): ratio ':'`** |
| Neural `sym_meaning` | N/A | `ratio (1.0)` | **`ratio (1.0000)`** |
| Neural `slot_roles` | `unknown` × 3 | `left/right/total (1.0)` | **`left/right/total (1.0000)`** |
| Step 3 | `sub(5, 5) = 0` | `add(3, 5) = 8` | **`add(3, 5) = 8` (`p=1.0000`)** |
| Step 5 | `sub(0, 40) = -40` | `div(40, 8) = 5` | **`div(40, 8) = 5` (`p=1.0000`)** |
| Step 7 | *(none)* | `mul(5, 5) = 25` *(flipped)* | **`mul(5, 3) = 15` (`p=0.9941`)** |
| Final Output (Gold `15.0`) | **`-40.0` (FAIL)** | `25.0` (FAIL) | **`15.0` (EXACT PASS)** |

---

## 4. Complete Report Index & Verification Artifacts

1. `reports/m23-uir/m13-symbol-failure-forensics-report.md` — Phase 1 white-box trace, live run recovery, counterfactuals
2. `reports/m23-uir/m13-mathematical-symbol-coverage-audit.md` — Phase 2 38-probe symbol & dead-token audit
3. `reports/m23-uir/m13-broader-comprehension-audit.md` — Phase 6 18-probe broader comprehension audit & 6 grounding bug fixes
4. `reports/m23-uir/m13-symbol-relational-architecture-design.md` — `T5`, `rel_grounding`, `RelationalSlotGraph`, Pre-GRU contrastive coreference & matched-entity Bi-GRU pool
5. `reports/m23-uir/m13-symbol-relational-ablation-results.md` — Controlled `E0–E5` ablation matrix, per-category breakdown, zero-shot entity-swap probes
6. `reports/m23-uir/m13-symbol-relational-data-and-freeze-manifest.md` — Pre-training SHA-256 freeze manifest, dataset composition, honest analysis of 7 residual Phase 5 misses
7. `reports/m23-uir/m13-symbol-investigation-consolidated-verdict.md` — This executive verdict

---

## 5. Honest Remaining Limitations & M14 Recommendations

1. **Dual-entity comparative queries (`CF05`: `"女生比男生多多少人？"`)**: When both ratio entities appear in the query clause, `unique_context_match` matches both equally; M14 should pair `coref_match_gate` with a dedicated binary `is_dual_entity_diff` structural channel (`count(unique_matches) >= 2`).
2. **Partition-count numeral filtering (`SR04` `"两组"`, `SR18` `"two segments"`)**: Excluding partition-count words immediately preceding `组/份/segments/parts` from arithmetic operand slots will cleanly eliminate `3` of the `7` remaining Phase 5 misses (`SR04`, `SR18`, `SR21`) without heuristics.
3. **Clock-duration arithmetic (`S03`: `9:30` to `10:15`)**: Adding a `time_diff_minutes` tool to the M23-UIR tool library would unlock temporal duration word problems cleanly.
4. **Studio Promotion Readiness**: Frozen `m13/` remains untouched for backwards comparability; `E5_CorefCombined` (`1.67M`, `m13_rel/`) is verified ready to be wired as an optional `m13-rel-flash` Studio runtime once approved by the user.
