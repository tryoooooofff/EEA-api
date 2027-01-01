# M15.8 Stage 0 Failure Analysis (`M15_8_FAILURE_ANALYSIS.md`)

**Date (UTC):** `2026-12-04`  
**Status:** **`VERIFIED`** (`113` live failures from `A0` on `m15_5_blind_120q`, `332` live failures from `M15.5 DetOnly` on `m15_6_corpus_dev`, plus surviving `m15_6`/`m15_7` schema & corpus audits; raw traces in `reports/m23-uir/m15_8/stage0_failure_traces.json`)

---

## 1. Failure Distribution Summary

On `m15_5_blind_120q` (`120` authentic blind problems):
- **`A0` (`S2-12M + A3 + E5_CorefCombined`, `19.38M` params):** `7/120 (5.83%)` (`113` failures):
  - `output_count_mismatch`: `56` (`49.6%` of failures)
  - `output[0]_value`: `51` (`45.1%` of failures)
  - `output[0]_status`: `6` (`5.3%` of failures)
- **`M15.5 Deterministic-Only` on `m15_6_corpus_dev` (`651` items):** `319/651 (49.00%)` (`332` failures):
  - `0/14` `coreference`, `0/36` `implicit_casual`, `0/14` `negation_condition`, `0/20` `sequential_chain`, `0/48` `sequential_varied`, `0/25` `ambiguous_missing`, `54/153 (35.29%)` `single_goal`.

---

## 2. Representative Trace Autopsy (`>=40` Cases Across Axes A–D)

### Axis A — Clause-to-Goal & Multi-Goal Failures
| ID (`Cat / Lang`) | Prompt Excerpt | Earliest Incorrect Decision | Gold vs Predicted |
|---|---|---|---|
| `b001` (`sequential / en`) | *"Start with a project budget of 240 credits, spend 65 on sensors, then split what remains equally across 5 teams."* | **Stage C:** Single-turn decoder ignores 2-step sequential dependency (`240-65 -> /5`) | Gold `[35.0]` vs `A0` `[15595.0]` (`240*65 - 5` or `subtract` misbound) |
| `b002` (`sequential / en`) | *"rides 18 km in the morning, rides twice that distance... stops 7 km short of a 60 km target — wait..."* | **Stage C/D:** Fails to decompose implicit `"twice that"` (`2*18`) + distractors `"60"` & `"7"` | Gold `[47.0]` vs `A0` `[2.0]` |
| `b003` (`sequential / en`) | *"Take 14, add 19 to it, multiply that sum by 3, and subtract 24 at the end."* | **Stage C:** Collapses 3-goal sequential chain into 1 operation | Gold `[75.0]` (`3` goals) vs `A0` `[57.0]` (`1` `subtract`) |
| `b004` (`sequential / en`) | *"96 croissants. It sold 36 before noon, baked 24 fresh... packed... into boxes of 12."* | **Stage C:** Collapses 3-goal `(96-36+24)/12` into 1 `subtract` | Gold `[7.0]` vs `A0` `[3456.0]` |
| `b005` (`sequential / en`) | *"500 dollars. After a 20% bonus is added, a 45 dollar fee is deducted."* | **Stage C/E:** Skips `PCT_ADD(500, 20)` and runs `500-45` | Gold `[555.0]` vs `A0` `[455.0]` |
| `b026` (`multi_output / en`) | *"How many minutes are in 3.5 hours, and how many seconds are in 3.5 hours? Give both values."* | **Stage C:** `decoded_num_outputs=1` instead of `2` | `output_count_mismatch: 1 != 2` |
| `b027` (`multi_output / zh`) | *"14 乘以 6 等于多少，还有 95 减去 28 等于多少？请把这两个结果分别给我。"* | **Stage C:** Single-output bottleneck drops second independent goal | `output_count_mismatch: 1 != 2` |
| `b029` (`multi_output / en`) | *"Given... 12, 18, 24, and 30, tell me their total sum, their mean, and their range."* | **Stage C:** `decoded_num_outputs=1` instead of `3` | `output_count_mismatch: 1 != 3` |
| `b051..b075` (`combined / *`) | *"Return BOTH intermediate and final"* / sequential + multi-output | **Stage C:** `0/25 (0%)` on `combined` — `A0` cannot emit intermediate `report_to_user=True` | `output_count_mismatch` or wrong value (`25/25` fail) |
| `cdev` `implicit_casual` (`0/36`) | Informal phrasing without explicit textbook cues (*"split 120 3 ways..."*, *"打八折"*) | **Stage B/C:** Deterministic regex rules fail `36/36`; `A0` misreads informal ops | `0/36` for `DetOnly` |
| `cdev` `negation_condition` (`0/14`) | Conditional / negated instructions (*"ignore X"*, *"if sum > 100"*) | **Stage B/E:** `m15_6_train` has `0.00%` `cond_type != NONE`; `DetOnly` ignores negation | `0/14` for `DetOnly` |

### Axis B — Typed Numeric Grounding & Entity-ID Failures
| ID / Pattern | Prompt Excerpt | Earliest Incorrect Decision | Root Cause |
|---|---|---|---|
| `b076..b090` (`multi_entity / *`) | `15` items comparing `Server 1 / Server 2`, `Group A / Group B`, `第 1 组 / 第 2 组` | **Stage D:** `A0` `0/15 (0%)`, `DetOnly` `0/15 (0%)` | `A0` `a0_pred_roles=[None, ...]`; no entity-to-number binding |
| `m157_b_169` (`m15_7` pre-freeze forensic) | *"第 1 组 30 分，第 2 组比它多 20 分，第 3 组是第 2 组减 15 分... 输出三组总分及最高组与最低组之差"* | **Stage D:** `extract_raw_number_spans` emits `9` spans `[1, 30, 2, 20, 3, 2, 15, 2, 1]` where `6` are `ENTITY_ID` labels | Index shift corrupts `@num_*` pointers (`@num_5=2` vs `@num_6=15`) |
| `b002` / `b007` (`distractor`) | *"wait: ignore the 160 GB total used note..."* / *"short of a 60 km target — wait..."* | **Stage D:** Distractor quantities treated as `NUMERIC_VALUE` operands | No learned `DISTRACTOR` classification prior to pointer binding |
| `b012` / `b005` (`PCT_*`) | *"1000 元，第一年上涨 10%，第二年下跌 10%"* / *"20% bonus"* | **Stage D:** `%` rate not typed as `PERCENTAGE` feeding `PCT_ADD`/`PCT_SUB` | `A0` binds raw `10` or `20` into `ADD`/`SUB` |
| `b091..b100` (`partial` & `ambiguous`) | Missing operand or contradictory constraint (`0/10` + `0/10` for `A0`) | **Stage C/D:** Emits numeric guess or wrong clarify status (`output[0]_status`) | Missing `UNKNOWN_NUMERIC_ROLE` / insufficient-info gate |

### Axis C — Complex Graph Failures (`3–8` Goals, Shared Intermediates, Branch Merging)
- In `m15_6_train.jsonl` (`2,952` items): **`0.00%` (`0/2952`)** have `5–8` goals and **`0.00%`** have conditional branches (`cond_type != NONE`).
- `A0` is structurally capped at single-turn flat CoT (no `@res_1..@res_7` DAG memory), yielding **`0/50`** across `sequential` + `combined` on `m15_5_blind_120q`.
- Even `M15.4 GoalInventory` (`DetOnly`) gets `0%` on `3..8`-goal prompts (`draft_blind_250q`: `0/35`) and only `24%` (`6/25`) on `m15_5_blind_120q` `combined`.

### Axis D — Operation Coverage Gaps (`m15_6_train` vs Target)
- Operations absent (`0` examples) from `m15_6_train.jsonl`: **`MAX_VAL`**, **`MIN_VAL`**, **`MOD`**, **conditional `IF_*`**, and explicit **`UNIT_CONV`** tool labeling (unit conversions were implicit `MUL`/`DIV`).
- Operations severely underrepresented (`<1.5%` of train): `EQ_X_PLUS_B_MUL_A` (`36`), `MEAN_SERIES` (`36`), `RANGE_SERIES` (`36`), `PCT_SHARE` (`48`).

---

## 3. Quantified Hypotheses Driving M15.8 Stages 1–6

1. **H1 (Stage 1 — Clause-First Goal Decomposition):** Supervising explicit **clause boundaries + `goal_count (1..8)` + `requested_output_count` + `report_to_user` per step** conditioned on `S2-12M` contextual states will raise multi-goal (`sequential`, `multi_output`, `combined`) exact completion far above `A0`'s `0–4%` baseline (`>60%` target on `m15_8_dev_80q`).
2. **H2 (Stage 2 — Typed Numeric Grounding Before Pointer Binding):** Classifying every lexically scanned span into `11` learned semantic roles (`ENTITY_ID`, `INSTRUCTION_INDEX`, `QUESTION_INDEX`, `NUMERIC_VALUE`, `UNIT_VALUE`, `PERCENTAGE`, `RATIO_COMPONENT`, `DATE_OR_TIME`, `DISTRACTOR`, `RESULT_REFERENCE`, `UNKNOWN_NUMERIC_ROLE`) + entity cluster **before** computing pointer keys (`K_span`) will eliminate `Group 1/2` and `Step 1/2` `@num_*` index-shift errors.
3. **H3 (Stage 3–4 — Compositional Curriculum + Seed-Authored Contrastive Data):** Replacing `0%`-`>=5`-goal `m15_6_train` with `300+` genuinely authored semantic seeds across `20% / 35% / 30% / 15%` goal-count difficulty (`1–2 / 3–4 / 5–6 / 7–8`), `MAX_VAL/MIN_VAL/MOD/UNIT_CONV/IF_*`, and minimal contrastive pairs will close the structural generalization gap without template overfitting.
