# M13 Mathematical Symbol & Relational Failure — White-Box Forensics Report (Phase 1)

**Date**: 2026-11-29  
**Branch**: `arena/45f74588-eea` (baseline HEAD `5b50ce0`, frozen M13 Flash `E8_M13BiAttnFlash-seed43.pt`, `1,288,729` params)  
**Primary Artifacts**:
- `reports/m23-uir/m13-symbol-forensics-artifacts/recovered_live_runs.json`
- `reports/m23-uir/m13-symbol-forensics-artifacts/phase1_exact_repro_trace.json`
- `reports/m23-uir/m13-symbol-forensics-artifacts/ratio_3_5_trace_E0.json`
- `reports/m23-uir/m13-symbol-forensics-artifacts/ratio_3_5_trace_E5.json`

---

## 1. Incident Summary & Live Studio Run Recovery

During live interactive evaluation of frozen M13 (`m13-flash` / `m13-compact`) in EAA Studio (`http://127.0.0.1:3000`), four routine bilingual mathematical prompts failed catastrophically despite M13's strong legacy benchmark scores (`Bench B = 29/30`, `Bench C = 28/30`, `15Q = 13/15`). All six live runs were recovered verbatim via `GET /api/runs/<id>` into `recovered_live_runs.json`:

| Run ID | Raw Live Studio Input | Gold Output | Live M13 Output | Failure Mode |
|---|---|---:|---|---|
| `2d65f739-60f` | `班级里男生与女生人数比为 3:5，全班共 40 人，男生有多少人？` | `15` | **`-40`** (`Compact`: `600`) | Ratio `3:5` misread as subtraction chain `5 - 5 = 0; 0 - 40 = -40` |
| `e539b837-2f2` | `一辆车以 60 km/h 行驶 2.5 小时，行驶了多少公里？` | `150` | **`24`** | Rate `km/h` unrecognized; executed `divide(60, 2.5) = 24` instead of `multiply` |
| `10d473ac-298` / `85b82fdd-2c7` | `一个长方形长 8 cm、宽 5 cm，面积和周长分别是多少？` | `[40, 26]` | **`-7`** / **`45`** | Multi-output geometry collapsed to wrong single arithmetic op |
| `49c86650-1d1` / `b9732810-738` | `单位换算：2.5 千克 → 克` | `2500` | **`0.0025`** / `needs_clarification` | `千` inside `千克` grounded as spurious `1000` (`[2.5, 1000]`); `→` OOV byte-shattered |

---

## 2. Exact White-Box Reproduction of the `3:5` Failure (`E0` Frozen M13 Flash)

### 2.1 Instrumentation Invariance Verification
Running `diagnostics/m13_symbol_forensics.py` with full forward/gradient hooks attached versus uninstrumented `run_m13_turn` yielded:
- **Maximum absolute logit deviation**: **`0.0`** (`instrumentation_invariance_max_abs_diff = 0.0`)
- **Reproduced `E0` Flash output**: `subtract(5.0, 5.0) = 0.0 -> subtract(0.0, 40.0) = -40.0` (exact match to live Studio run `2d65f739-60f`)
- **Reproduced `E0` Compact output**: `multiply -> 600.0` (`3 * 5 * 40`)

### 2.2 Stage-by-Stage Causal Trace on `E0` (`T4_hybrid_subword_byte`, `vocab=1880`)

1. **Tokenization & Byte-Shattering (`token_len = 45` for a 29-character prompt)**:
   - The colon `:` **did NOT disappear**: it survived atomically at **`token_pos = 24` (`token_id = 31`)**, flanked directly by `<num_0>` (`pos=23`, `raw='3'`) and `<num_1>` (`pos=25`, `raw='5'`).
   - However, common Chinese entity nouns were **shattered into 3-byte UTF-8 fallback sequences**:
     - `级` → `<b_e7> <b_ba> <b_a7>`
     - `男` → `<b_e7> <b_94> <b_b7>` (appears twice!)
     - `生` → `<b_e7> <b_94> <b_9f>` (appears three times!)
     - `女` → `<b_e5> <b_a5> <b_b3>`
   - Full token stream (43 content tokens + `<bos>`/`<eos>` = 45):
     `['班', '<b_e7>', '<b_ba>', '<b_a7>', '里', '<b_e7>', '<b_94>', '<b_b7>', '<b_e7>', '<b_94>', '<b_9f>', '与', '<b_e5>', '<b_a5>', '<b_b3>', '<b_e7>', '<b_94>', '<b_9f>', '人', '数', '比', '为', '<num_0>', ':', '<num_1>', '，', '全', '班', '共', '<num_2>', '人', '，', '<b_e7>', '<b_94>', '<b_b7>', '<b_e7>', '<b_94>', '<b_9f>', '有', '多', '少', '人', '？']`
   - Thus **`oov_rate = 0.0` was misleadingly reassuring**: byte fallback hid OOV collapse while inflating length by 55% and destroying lexical identity of `男生`/`女生`.

2. **Number Grounding (`m13_number_grounding.py`)**:
   - Grounded values were numerically accurate: `[slot_0=3.0, slot_1=5.0, slot_2=40.0]`.
   - **Critical architectural omission**: every slot received `kind='number'`, `semantic_role='unknown'`, and **zero relational edges**. The fact that `:` sat directly between `slot_0` and `slot_1` (`char 13..16`) was completely invisible to the slot representation and `SpanNumberPointer`.

3. **Embedding Geometry & Attention Forensics on `:` (`token_id = 31`)**:
   - Training corpus (`m13_train_full.jsonl`, `16,765` rows) statistics:
     - `:` appeared `2,577` times as a **prose/header punctuation delimiter** (`punctuation_delimiter = 3,760` total across `:` and `：`), and **`0` times in a `\d[:：]\d` ratio context**.
     - `:` embedding L2 norm = `9.2219`; nearest cosine neighbors: `['@@po' (0.391), '效' (0.368), '#' (0.367), 'tally' (0.348), '<b_f9>' (0.333)]` — zero mathematical semantics.
     - `比` (`token_id = 580`) appeared `51` times in `m13_train_full.jsonl`, **100% in comparative subtraction prompts** (`"A 比 B 多/少多少"`), never in a ratio context (`"人数比为"`, `"比例"`).
   - Multi-head attention across the 4 pooling heads of `PackedBiGRUMultiAttnEncoder`:
     - Attention on `:` (`pos=24`): `[0.00711, 0.00062, 0.00000, 0.00002]` → **mean `0.00194` (0.19%)** — effectively ignored during sequence pooling.
     - Top attention/gradient mass went to byte-shattered `生`/`男` fragments (`<b_9f>` `attn=0.1777`, `g_parse=2.655`; `<b_94>` `attn=0.1006`, `g_parse=2.007`) and `班`/`<num_2>` (`attn=0.1398`).

4. **Execution Step Failure**:
   - **Step 1 (`understand`)**: `比` triggered `parsed_type = subtract` (confidence `0.893`), `num_outputs = 1`, `ambiguity = clear`.
   - **Step 3 (`tool`)**: `tool = subtract`, `operand_a = ref_1 (5.0)`, `operand_b = ref_1 (5.0)` → `0.0`. Because `SpanNumberPointer` reads only isolated local GRU states around `<num_0>`/`<num_1>` without relational slot typing, it collapsed both pointers onto `slot_1`.
   - **Step 5 (`tool`)**: `tool = subtract`, `operand_a = ref_3 (0.0)`, `operand_b = ref_2 (40.0)` → **`-40.0`**.
   - **Step 7 (`answer`)**: declared complete with `-40.0`, zero anomalies flagged by the consistency checker.

---

## 3. Counterfactual Perturbation Matrix on Frozen `E0`

To separate tokenization, language, syntax, and corpus effects, 8 controlled counterfactual variants of the `3:5` prompt were run on frozen `E0` Flash:

| Variant | Perturbation | `E0` Tool Trace | `E0` Output | Gold | Diagnosis |
|---|---|---|---:|---:|---|
| `orig_3_colon_5` | Original `3:5` ZH | `subtract(5,5)=0; subtract(0,40)=-40` | `-40.0` | `15` | `比` triggers subtract; `:` ignored |
| `fullwidth_colon` | `3:5` → `3：5` | `add(3,5)=8; divide(8,40)=0.2` | `0.2` | `15` | Inverted division (`sum/total`), no ratio multiply |
| `word_bi_3bi5` | `3:5` → `3 比 5` | `multiply(3,5)=15; subtract(15,40)=-25` | `-25.0` | `15` | Accidental `3*5=15` followed by `比→subtract` |
| `en_ratio_3_colon_5` | English `ratio ... 3:5` | `add(5,5)=10; divide(10,40)=0.25` | `0.25` | `15` | Even in English, `:` has zero ratio semantics; `5+5` duplicate binding |
| `en_ratio_3_to_5` | English `3 to 5` | `divide(5,3)=1.667` | `1.667` | `15` | Ignores total `40` completely |
| `en_ratio_total_first` | `40 students ... 3:5` | `divide(40,3)=13.333` | `13.333` | `15` | Naive `total / a` instead of `total / (a+b) * a` |
| `zh_ratio_total_first` | `40名学生按3:5...第一份` | `add(40,3)=43` (`known=[40,3,5,1]`) | `43.0` | `15` | Spurious `一` inside `第一份` grounded as `slot_3 = 1.0`! |
| `no_colon_space` | `3 和 5` (no colon) | `add(3,5)=8; divide(8,40)=0.2` | `0.2` | `15` | Identical to `3：5` — proves `:` contributed near-zero signal |

**Key Counterfactual Finding**: **0/8 variants passed** on `E0` — whether ASCII `:`, full-width `：`, Chinese `比`, or English `ratio / to`. This proves the root cause is **NOT** a single punctuation glitch or Chinese-only tokenizer quirk; it is a **four-layer systemic deficit**:
1. **Data Deficit**: `0` ratio examples (`\d[:：]\d = 0`), `699/1880 (37.2%)` dead vocabulary tokens at `freq = 0`, and `比` 100% confounded with subtraction.
2. **Tokenizer Deficit (`T4`)**: Byte-shattering common CJK nouns (`男生/女生/级`) and missing Unicode math operators (`−, ≤, ≥, ≈, →`).
3. **Grounding & Relational Representation Deficit**: `m13_number_grounding.py` outputs isolated numeric slots with `semantic_role = unknown`, zero pairwise relation edges, and 6 parsing bugs (including `第一份 → 1.0`, `千克 → 1000`, `84 / 7 → 12.0`).
4. **Architectural Deficit**: `PackedBiGRUMultiAttnEncoder` + `SpanNumberPointer` lack relational message passing over numeric slots and lack query-to-context entity coreference for zero-shot unseen nouns (`男生` vs `女生`).

---

## 4. Direct Before/After Comparison (`E0` vs `E5_CorefCombined`)

With the full principled solution (`E5_CorefCombined`, `1.67M` params, `T5_symbol_preserving` + `rel_grounding` + `RelationalSlotGraph` + auxiliary relation/role/symbol supervision + Pre-GRU 3-channel contrastive query coreference + matched-entity Bi-GRU pool):

| Stage on `班级里男生与女生人数比为 3:5，全班共 40 人，男生有多少人？` | `E0` Frozen M13 Flash | `E5_CorefCombined` (Fixed) |
|---|---|---|
| Token length (content + `<bos>/<eos>`) | `45` (15 UTF-8 byte fallbacks) | **`31`** (`0` byte fallbacks; `男, 女, 生, 级, :` atomic) |
| Extracted relation graph | None (`[]`) | `RelationEdge(slot_0=3, slot_1=5, rel='ratio', sym=':', span='3:5')` |
| Neural `sym_meaning` prediction | N/A (none) | **`ratio`** (`p = 1.0000`) |
| Neural `pair_relation` prediction | N/A (none) | **`(slot_0, slot_1): ratio`** (`p = 1.0000`) |
| Neural `slot_role` predictions | `unknown, unknown, unknown` | `slot_0: ratio_left (1.0)`, `slot_1: ratio_right (1.0)`, `slot_2: ratio_total (1.0)` |
| Execution plan & posterior probs | `sub(5,5)=0; sub(0,40)=-40` | `add(ref_0=3, ref_1=5)=8 (p=1.0/1.0)` → `div(ref_2=40, ref_3=8)=5 (p=1.0/1.0)` → `mul(ref_4=5, ref_0=3)=15 (p=1.0/0.9941)` |
| Final output | **`-40.0`** (FAIL) | **`15.0`** (EXACT PASS) |
| Live Studio 4-query suite | **`0/4 (0.0%)`** | **`4/4 (100.0%)`** |
