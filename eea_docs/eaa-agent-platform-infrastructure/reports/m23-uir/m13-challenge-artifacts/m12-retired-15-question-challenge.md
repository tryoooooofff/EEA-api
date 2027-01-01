# PART XIV — Final Agent-Authored 15-Question Real-World Challenge

> **Date:** 2026-11-28 (UTC)  
> **Repository Branch:** `arena/45f74588-eea`  
> **Author:** Arena Agent (all 15 questions authored independently from scratch, frozen prior to inference)  
> **Artifact Bundle:** `reports/m23-uir/m13-challenge-artifacts/` (`questions_15_frozen.json`, `rubric_15_independent.json`, `checksums_freeze_manifest.json`, `raw_traces_m23_models.json`, `raw_traces_p1_rule.json`, `raw_traces_p2_altencoder.json`, `scores_verified.json`)

---

## 1. Provenance, Candidate Freeze & Anti-Contamination Verification

### 1.1 Honest Milestone Provenance Disclosure
**M13 architecture modifications and M13 training have NOT yet been executed in this repository.** The latest completed milestone in `training/nla/m23-uir/` is **M12 — Agent Teacher + Cycle 1** (commits `bff4038`, `0ee500f`, `704f68b`, 73/73 regression tests passing).

Accordingly, in strict compliance with Sections 15.4 and 15.7 (zero fabrication):
- **Primary Frozen Evaluated Candidate:** **`M12 FlashA (Cond D_c1, seed 29, epoch 10)`** (`1,171,686` parameters, M12 shared train-only vocabulary `V = 796`), which was the best balanced checkpoint produced in M12 (`67.78%` Frozen `M12_ACC`, `72.15%` `S6_ACC`, `61.43%` Stage 5 Natural).
- **Secondary M12 FlashA Reference:** **`M12 FlashA (Cond D_c1, seed 43, epoch 10)`** (`1,171,686` parameters; highest `S6_ACC` `78.41%`, lower `NAT` `50.86%`) included to measure out-of-distribution seed variance.
- **Historical / Reference Comparisons Run Live on the Exact Same 15 Questions:**
  1. **`M12 Aplusplus (Cond D_c1, seed 17, epoch 12)`** (`326,450` parameters, `V = 796`) via genuine `s6_evaluator.EpisodeSimulator`.
  2. **`Stage 6 FlashA (seed 17)`** (`1,134,438` parameters, `V = 408`, pre-M12 baseline) via genuine `s6_evaluator.EpisodeSimulator`.
  3. **`P1.0-rule (eea-p1.0-rule)`** via genuine `src/lib/nla/m21/live-solve.ts` (`m21_rule_infer.py` + M2.1 verifier/executor/critic/repair).
  4. **`P2.0-AltEncoder (baseline)`** & **`P2.0-AltEncoder (combined)`** (`MathBrainV2-AltEncoder`, `369K` DAG planner over pinned `intfloat/multilingual-e5-small` ONNX encoder `V = 250,037`, `max_seq_len = 96`) via genuine `m10_altencoder_infer.py` + `src/lib/nla/m22/bridge.ts` (`runPipelineV2`).
- **Unavailable / Not-Yet-Produced Models (Explicitly Reported, Zero Fabrication):**
  - **`Final M13 Aplusplus`** and **`Final M13 Flash`**: **NOT PRODUCED** — M13 architecture changes and training have not yet been executed.
  - **Legacy neural `P1.0` (`planner-v1-selected.pt`) and legacy neural `P2.0` (`planner-v2-selected.pt`)**: Checkpoint `.pt` files exist locally (checksums recorded below), **but their required frozen ONNX encoder bundle** (`/tmp/eaa-nla-cache/gate1a-bundle/pruned/pruned/model-int8.onnx`, legacy SHA-256 `beb2ba3abf6255398787e648a8e10982223fbc654db8e8f9a0840b05e87f7045`) is absent from this sandbox and cannot be fetched offline. Per `m10_altencoder_features.py`, substituting the mismatched AltEncoder ONNX bundle would corrupt legacy weights (`matchesLegacyCacheEncoder = False`), so legacy neural P1.0/P2.0 inference was honestly skipped rather than corrupted or fabricated. `P1.0-rule` and `P2.0-AltEncoder` (`baseline` and `combined`) serve as verified live historical comparisons.

### 1.2 Pre-Inference Freeze Checksums (SHA-256)
All artifacts below were frozen and hashed at **`2026-11-28T20:00:08.812363+00:00`** *before* any model executed on the challenge questions (`reports/m23-uir/m13-challenge-artifacts/checksums_freeze_manifest.json`):

| Artifact | Path | Bytes | SHA-256 |
|---|---|---:|---|
| Frozen 15 Questions | `reports/m23-uir/m13-challenge-artifacts/questions_15_frozen.json` | 5,816 | `39b5173499f242c70e06bb2187a7ff1bb16779ce32c634da7b33e938971909d7` |
| Independent Rubric & Key | `reports/m23-uir/m13-challenge-artifacts/rubric_15_independent.json` | 9,282 | `f48fe030b96e5413e33d8a0eab9ac76d6db58d7fd6a2f43aa55d13efcac4af75` |
| **Primary Candidate (`M12 FlashA seed 29`)** | `training/nla/m23-uir/agent_teacher/checkpoints/m12-FlashA-condD_c1-seed29-epoch10.pt` | 4,714,589 | `51fcabfe08acb69c98b46d2cf9f6149e17c60bf1fc0dcef66a96ef72f3094810` |
| Secondary Seed (`M12 FlashA seed 43`) | `training/nla/m23-uir/agent_teacher/checkpoints/m12-FlashA-condD_c1-seed43-epoch10.pt` | 4,714,589 | `7cf8a50b8db217977024ff7fc01e055d4ec72cc4318f5807ad2d9788300723e` |
| `M12 Aplusplus (seed 17)` | `training/nla/m23-uir/agent_teacher/checkpoints/m12-Aplusplus-condD_c1-seed17-epoch12.pt` | 1,333,610 | `1dcb1ab07aa3e10b32684798837a9eb443553f42660cab1cb65442d7add7cfbd` |
| `Stage 6 FlashA (seed 17)` | `training/nla/m23-uir/checkpoints/flash/flash-FlashA-seed17.pt` | 13,674,799 | `a5470189e3dc53424ae7f2e0263b9e0d78e368c1809c82d799fff74f1b5e049d` |
| `P2.0-AltEncoder (baseline)` | `training/nla/m10/m102/altencoder/checkpoints/baseline/planner-v2-selected.pt` | 4,728,743 | `d3ec02ccb14ff8ac7513d7b3dc5e3058da77650663fc9c06861f851deb8c3525` |
| `P2.0-AltEncoder (combined)` | `training/nla/m10/m102/altencoder/checkpoints/combined/planner-v2-selected.pt` | 4,728,743 | `a7894a1e1bbfe80532d14d8622b068838339702b0f6a6f368fae730dd6dabb68` |
| Legacy `P1.0` (blocked: no ONNX) | `training/nla/m21/checkpoints/planner-v1-selected.pt` | 1,484,188 | `20bf9874feb1078c9402ace39a69e886abfcbd968fae024fffc7f55456e9f241` |
| Legacy `P2.0` (blocked: no ONNX) | `training/nla/m22/checkpoints/planner-v2-selected.pt` | 5,280,176 | `e8842f6d01628979570c3d1a55180ee6081361c4cecee36c543d0ba7930dd587` |
| Tokenizer (`M12 shared, V=796`) | `training/nla/m23-uir/agent_teacher/datasets/m12_shared_tokenizer.json` | 8,179 | `d09c6f9dabfc8f46fa56170f3bc070e9d0e23adaf5e2a10f011fbcc7de106310` |
| Tokenizer (`Stage 6, V=408`) | `training/nla/m23-uir/data/stage6/tokenizer.json` | 4,373 | `4467598070a9faf8684db8c11f182830ca9c62bd9ffb7aba09887b75d6b2c111` |
| Arch (`flash_model.py`) | `training/nla/m23-uir/scripts/flash_model.py` | 20,024 | `1be50d28b07f1eb277b32323f168617049e11d43b95fc07713a3e76c41e24636` |
| Arch (`s6_model.py`) | `training/nla/m23-uir/scripts/s6_model.py` | 21,593 | `ffb20f9ded1ec3554bb530bb3518ba1a26b938f2be7afa09177b24bd428a12d0` |
| Harness (`s6_evaluator.py`) | `training/nla/m23-uir/scripts/s6_evaluator.py` | 30,677 | `b2eda0367fa21d23d1c742f0f70dcddae147212bd34441b108aa3f6f3de67258` |
| Tools (`m23_tools.py`) | `training/nla/m23-uir/scripts/m23_tools.py` | 2,884 | `9372a0ab1fd79fd67a7965b20b5069723e3f7fa8e335865028504184c9898920` |


### 1.3 Automated Anti-Contamination Verification
Before running any model, all 15 questions and 2 multi-turn follow-ups (17 utterances total) were scanned against **52,733 rows across 32 dataset files** spanning Stage 4, Stage 5, Stage 6, M12 Agent Teacher (pilot/train/dev/acceptance), M21, and M22:
- **Exact matches:** **`0 / 17`**
- **Maximum character 5-gram Jaccard similarity:** **`0.1130`** (Q13 against `m12_acceptance.jsonl`; 5 of 17 utterances had `0.0000` overlap)
- **Language distribution (verified against Section 15.2):** **7 English** (`Q01, Q03, Q05, Q08, Q11, Q13, Q15`), **6 Chinese** (`Q02, Q06, Q07, Q09, Q10, Q12`), **2 Mixed ZH-EN** (`Q04, Q14`) — satisfies `≥5 ZH`, `≥5 EN`, `≥2 Mixed`.
- **Contamination status:** **PASS — Strictly Untouched Evaluation Set.**

---

## 2. Executive Scoreboard & Cross-Model Comparison

Every question was scored independently on the **0–5 rubric (Section 15.8)** after manually inspecting every step of every model's genuine execution trace. Accidental numeric matches via invalid reasoning paths were explicitly penalized and flagged.

### 2.1 Overall Comparison Across All Evaluated Models

| Model | Architecture / Encoder | Total Score | % Score | Full Success (5) | High Success (≥4) | Partial (1–4) | Failed (0) | Strict E2E (5/5) | Effective E2E (≥4/5) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M12 FlashA (seed 29)` ★ Primary** | **1.17M Recurrent (`V=796`, scratch)** | **27 / 75** | **36.00%** | **2** | **3** | **8** | **5** | **13.3%** | **20.0%** |
| `P2.0-AltEncoder (combined)` | 369K DAG + 118M E5-small (`V=250K`) | 19 / 75 | 25.33% | 1 | 2 | 6 | 8 | 6.7% | 13.3% |
| `P1.0-rule (eea-p1.0-rule)` | Heuristic Rule Planner + M2.1 Critic | 18 / 75 | 24.00% | 1 | 2 | 5 | 9 | 6.7% | 13.3% |
| `M12 FlashA (seed 43)` (ref seed) | 1.17M Recurrent (`V=796`, scratch) | 15 / 75 | 20.00% | 0 | 0 | 8 | 7 | 0.0% | 0.0% |
| `P2.0-AltEncoder (baseline)` | 369K DAG + 118M E5-small (`V=250K`) | 15 / 75 | 20.00% | 0 | 1 | 6 | 9 | 0.0% | 6.7% |
| `M12 Aplusplus (seed 17)` | 326K Recurrent (`V=796`, scratch) | 14 / 75 | 18.67% | 0 | 1 | 8 | 7 | 0.0% | 6.7% |
| `Stage 6 FlashA (seed 17)` | 1.13M Recurrent (`V=408`, pre-M12) | 5 / 75 | 6.67% | 0 | 0 | 5 | 10 | 0.0% | 0.0% |
| `P1.0 (neural, legacy ONNX)` | 127K PlannerV1 + legacy E5 ONNX | *Unavailable* | — | — | — | — | — | — | — |
| `P2.0 (neural, legacy ONNX)` | 369K MathBrainV2 + legacy E5 ONNX | *Unavailable* | — | — | — | — | — | — | — |
| `Final M13 Aplusplus` | *M13 not yet produced* | *Not Produced* | — | — | — | — | — | — | — |
| `Final M13 Flash` | *M13 not yet produced* | *Not Produced* | — | — | — | — | — | — | — |

### 2.2 Breakdown by Language (`M12 FlashA seed 29` vs Comparisons)

| Language | Questions | `M12 FlashA (s29)` | `P2.0-Alt (comb)` | `P1.0-rule` | `M12 A++ (s17)` | `Stage 6 FlashA` |
|---|---|---:|---:|---:|---:|---:|
| **English (`en`)** | 7 (max 35) | 9 / 35 (25.7%) | **16 / 35 (45.7%)** | 6 / 35 (17.1%) | 7 / 35 (20.0%) | 2 / 35 (5.7%) |
| **Chinese (`zh`)** | 6 (max 30) | **13 / 30 (43.3%)** | 3 / 30 (10.0%) | 12 / 30 (40.0%) | 6 / 30 (20.0%) | 2 / 30 (6.7%) |
| **Mixed (`mixed`)** | 2 (max 10) | **5 / 10 (50.0%)** | 0 / 10 (0.0%) | 0 / 10 (0.0%) | 1 / 10 (10.0%) | 1 / 10 (10.0%) |
| **Total** | **15 (max 75)** | **27 / 75 (36.0%)** | 19 / 75 (25.3%) | 18 / 75 (24.0%) | 14 / 75 (18.7%) | 5 / 75 (6.7%) |

### 2.3 Breakdown by Task Category (`M12 FlashA seed 29`)

| Q | Scenario Category | Lang | Score | Status | Earliest Failure Stage |
|---|---|---|---:|---|---|
| Q01 | Simple everyday intent | EN | **3 / 5** | Partial | `tool_operand_binding` (`a=0, b=1` instead of `a=1, b=0`) |
| Q02 | Chinese multi-step reasoning | ZH | **5 / 5** | **Full Success** | None |
| Q03 | English multi-step reasoning | EN | **2 / 5** | Partial | `understand` (43.8% `<unk>`) & `observe` (stopped after step 1) |
| Q04 | Mixed ZH-EN natural request | Mixed | **5 / 5** | **Full Success** | None |
| Q05 | Decimal / percentage / financial | EN | **2 / 5** | Partial | `tokenization` (`'%'` is `<unk>`) & missing percentage tool/constant |
| Q06 | Negative / unfamiliar numeric | ZH | **2 / 5** | Partial | `number_extraction` (`+8` instead of `-8`) & `tokenization` (`'零'` is `<unk>`) |
| Q07 | Semantic contrast (give/receive) | ZH | **0 / 5** | Failed | `tokenization` (tail truncated, 37% `<unk>`) → `understand` (`'分'`→`divide`) |
| Q08 | Multi-sentence entity/role binding | EN | **0 / 5** | Failed | `tokenization` (truncated, 43.5% `<unk>`) → `understand` (`lcm` hallucination) |
| Q09 | Temporal ordering (reverse) | ZH | **0 / 5** | Failed | `tokenization` (`MAX_TOKEN_LEN=48` truncated entire question) |
| Q10 | Multiple requested outputs (3) | ZH | **4 / 5** | High Success* | `tokenization` (minor tail truncation; Slot 3 inferred via `还有` + triple prior) |
| Q11 | Dependent multi-goal (2 goals) | EN | **1 / 5** | Partial | `understand` (`num_outputs=2` vs `parsed_types=['add','none']` head disagreement) |
| Q12 | Missing info + multi-turn follow-up | ZH | **2 / 5** | Partial | `plan` (no `missing_info` gate) + no cross-turn memory + Turn-2 truncation |
| Q13 | Ambiguous + multi-turn follow-up | EN | **0 / 5** | Failed | `tokenization` (`'compare'` is `<unk>` → `amb=clear`, guessed `add`) |
| Q14 | Correction / changed condition | Mixed | **0 / 5** | Failed | `tokenization` (entire discount & question truncated past token 46) |
| Q15 | Tool error observation & recovery | EN | **1 / 5** | Partial | `understand` (raw `add(0,6)`) & `tool` during replan (`lcm` on `0` twice) |

### 2.4 Earliest Failure Stage Summary (`M12 FlashA seed 29`, 13 non-5/5 questions)
- **Tokenization / Truncation (`MAX_TOKEN_LEN=48`) / OOV (`V=796`)** as earliest root cause: **8 / 13** (`Q03, Q05, Q07, Q08, Q09, Q10*, Q13, Q14`)
- **Number extraction polarity stripping (`_NUM_RE`)**: **1 / 13** (`Q06`, compounded by OOV `'零'`)
- **Understand-step head disagreement / wrong intent**: **2 / 13** (`Q11, Q15`)
- **Plan-step missing gate & lack of cross-turn working memory**: **1 / 13** (`Q12`)
- **Tool operand-order binding (`a=0, b=1` positional shortcut)**: **1 / 13** (`Q01`)

---

## 3. Question-by-Question Evaluation & Trace Audit (Q01–Q15)

> Every single prompt below was passed unmodified to each model's genuine inference pipeline. Token counts reflect `m23_tokenizer.encode(text, max_len=48)` (`<bos>` + up to **46 content tokens** + `<eos>`).

---

### Q01 — Simple Everyday Request Requiring Correct Intent Recognition (`EN`)
- **User Message:** *"My coffee club ordered 6 bags of beans for $108 altogether. How much does a single bag work out to?"*
- **Expected Behavior:** Identify unit-cost division with reversed operand roles relative to surface order: `divide(108, 6) = 18`.
- **Tokenization (`M12 V=796`):** `23/46` content tokens (`truncated=False`), `7/23` `<unk>` (`30.4%`: `coffee, club, ordered, bags, beans, single, bag`). Extracted `known_values = [6.0, 108.0]`.
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - Decoded heads: `ambiguity=clear`, `missing_info=complete`, `num_outputs=1`, `parsed_types=['divide', 'none', 'none', 'none']`.
  - Step 2 (`plan`): `select_goal(0)`
  - Step 3 (`tool`): `call_tool(divide, a=0, b=1)` → `divide([6.0, 108.0])` → `ok=True, value=0.05555555555555555`
  - Step 4 (`observe`): `ready_to_verify` → Step 5 (`verify`): `bind_output(ref 2) = 0.05555555555555555` → Step 6 (`respond`): `done` (`anomalies={}`).
  - **Raw output:** `0.055556` (Gold: `18`).
- **Historical Comparison:** `P1.0-rule`: `multiply(6, 108)=648` (0/5). `P2.0-Alt (base)`: `multiply(6, 108)=648` (0/5). `P2.0-Alt (comb)`: **actually got step 1 `divide(108, 6)=18` in the right order**, then added a spurious `n2: multiply(n1, 108) = 1944` (2/5). `M12 A++`: `subtract(6, 108)=-102` (0/5). `Stage 6 FlashA`: `add(6, 108)=114` (0/5). `M12 FlashA (s43)`: `multiply(6, 108)=648` (0/5).
- **Assessment (`M12 FlashA seed 29`):** **Score: 3 / 5.** Earliest failure stage: **`tool` (operand ordering)**. Impressively recognized `divide` despite 30% OOV, but defaulted to left-to-right positional binding `(ref 0, ref 1)` instead of semantic denominator/numerator binding `(ref 1, ref 0)`.

---

### Q02 — Chinese Multi-Step Numerical Reasoning (`ZH`)
- **User Message:** *"我们办公室买了3箱水果，每箱有14个苹果，刚才开会大家吃掉了9个，茶水间里现在还剩多少个苹果？"*
- **Expected Behavior:** Two-step dependent calculation: `multiply(3, 14) = 42`, then `subtract(42, 9) = 33`.
- **Tokenization (`M12 V=796`):** `46/46` content tokens (barely fit with `truncated=False`!), `8/46` `<unk>` (`17.4%`: `才, 开, 会, 家, 吃, 茶, 现, 在`). Extracted `known_values = [3.0, 14.0, 9.0]`.
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - Decoded heads: `ambiguity=clear`, `missing_info=complete`, `num_outputs=1`, `parsed_types=['subtract', 'none', 'none', 'none']`.
  - Step 2 (`plan`): `select_goal(0)`
  - Step 3 (`tool`): `multiply([3.0, 14.0])` → `ok=True, value=42.0` (`refs=[3, 14, 9, 42]`)
  - Step 4 (`observe`): `note_observation` *(correctly continues the chain!)*
  - Step 5 (`tool`): `subtract([42.0, 9.0])` (`a=3, b=2`) → `ok=True, value=33.0` (`refs=[3, 14, 9, 42, 33]`)
  - Step 6 (`observe`): `ready_to_verify` → Step 7 (`verify`): `bind_output(ref 4) = 33.0` → Step 8 (`respond`): `done` (`anomalies={}`).
  - **Raw output:** `33` (Gold: `33`).
- **Historical Comparison:** `P1.0-rule`: `3*14 + 9 = 51` (3/5, wrong sign on step 2). `P2.0-Alt (base)`: `14*3 = 42` (2/5, dropped step 2). `P2.0-Alt (comb)`: `3+9 = 12` (0/5). `M12 A++` & `M12 FlashA (s43)`: `(3+14)*9 = 153` (1/5). `Stage 6 FlashA`: `add(3,14)=17`, bound `9` (0/5).
- **Assessment (`M12 FlashA seed 29`):** **Score: 5 / 5 (Full Success).** Completely unseen Chinese story, genuine intermediate-result reference (`ref 3 = 42.0`), zero anomalies, verified exact output.

---

### Q03 — English Multi-Step Numerical Reasoning (`EN`)
- **User Message:** *"I drove 45 miles before lunch and 75 miles after lunch. If my car gets 30 miles per gallon, how many gallons of gas did the whole trip take?"*
- **Expected Behavior:** Two-step chain: `add(45, 75) = 120`, then `divide(120, 30) = 4`.
- **Tokenization (`M12 V=796`):** `32/46` tokens (`truncated=False`), **`14/32` `<unk>` (`43.8%`**: `drove, miles, before, lunch, miles, lunch, car, miles, gallon, gallons, gas, did, ...`). Extracted `known_values = [45.0, 75.0, 30.0]`.
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - Decoded heads: `ambiguity=clear`, `missing_info=complete`, `num_outputs=1`, `parsed_types=['add', 'none', 'none', 'none']`.
  - Step 3 (`tool`): `add([45.0, 75.0])` → `ok=True, value=120.0`
  - Step 4 (`observe`): `ready_to_verify` *(terminated prematurely after step 1)* → Step 5 (`verify`): `bind_output(ref 3) = 120.0` → Step 6: `done`.
  - **Raw output:** `120` (Gold: `4`).
- **Historical Comparison:** `P1.0-rule`: `needs_clarification (no_cue)` (0/5). `P2.0-Alt (base)`: `speedDistanceTime(45,75)=0.6` rejected (0/5). `P2.0-Alt (comb)`: `percentOf(45,75)=3375` (0/5). `M12 A++`: `[add=120, lcm=120]` (2/5). `M12 FlashA (s43)`: `add(75,30)=105` (1/5). `Stage 6 FlashA`: `add(45,75)=120`, wrongly bound `30` (1/5).
- **Assessment (`M12 FlashA seed 29`):** **Score: 2 / 5.** Earliest failure stage: **`understand` (severe OOV `43.8%` erasing `miles/gallon/gas`) → `observe` early stop**. Computed step 1 (`120` miles) accurately, then returned the intermediate sum as the final answer.

---

### Q04 — Mixed Chinese-English Natural-Language Request (`Mixed`)
- **User Message:** *"我们团队这个sprint有4个backend工程师和3个frontend工程师，每人发了120块的meal voucher，总budget花掉了多少？"*
- **Expected Behavior:** Cross-lingual two-step reasoning: `add(4, 3) = 7`, then `multiply(7, 120) = 840`.
- **Tokenization (`M12 V=796`):** `40/46` tokens (`truncated=False`), `10/40` `<unk>` (`25.0%`: `团, sprint, backend, 师, frontend, 师, 发, 块, meal, voucher`). Extracted `known_values = [4.0, 3.0, 120.0]`.
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - Decoded heads: `ambiguity=clear`, `missing_info=complete`, `num_outputs=1`, `parsed_types=['multiply', 'none', 'none', 'none']`.
  - Step 3 (`tool`): `add([4.0, 3.0])` → `ok=True, value=7.0` (`refs=[4, 3, 120, 7]`)
  - Step 4 (`observe`): `note_observation`
  - Step 5 (`tool`): `multiply([7.0, 120.0])` (`a=3, b=2`) → `ok=True, value=840.0` (`refs=[4, 3, 120, 7, 840]`)
  - Step 6 (`observe`): `ready_to_verify` → Step 7 (`verify`): `bind_output(ref 4) = 840.0` → Step 8 (`respond`): `done` (`anomalies={}`).
  - **Raw output:** `840` (Gold: `840`).
- **Historical Comparison:** `P1.0-rule`: `4*3 - 120 = -108` (0/5). `P2.0-Alt (base)`: `4+3 = 7` (2/5, dropped step 2). `P2.0-Alt (comb)`: `fractionOf/subtract = 119.9` rejected (0/5). `M12 A++`: `add(3,120)=123` (1/5). `M12 FlashA (s43)`: `multiply(3,120)=360` (2/5). `Stage 6 FlashA`: `multiply(4,3)=12`, bound `120` (1/5).
- **Assessment (`M12 FlashA seed 29`):** **Score: 5 / 5 (Full Success).** Standout cross-lingual generalization: despite 25% `<unk>` on tech loanwords (`sprint, backend, frontend, meal, voucher`), M12 FlashA executed the exact 2-step chain with zero anomalies.

---

### Q05 — Decimal, Percentage, or Financial-Style Calculation (`EN`)
- **User Message:** *"A jacket is marked at $120.50, and today there's a 20% member discount. What will I pay at the register?"*
- **Expected Behavior:** Compute 20% off `$120.50`: `120.50 - (120.50 * 20 / 100) = 96.40`.
- **Tokenization (`M12 V=796`):** `25/46` tokens (`truncated=False`), `9/25` `<unk>` (`36.0%`: `jacket, marked, today, there's, '%', member, will, pay, register`). Extracted `known_values = [120.5, 20.0]`.
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - Decoded heads: `ambiguity=clear`, `missing_info=complete`, `num_outputs=1`, `parsed_types=['subtract', 'none', 'none', 'none']`.
  - Step 3 (`tool`): `subtract([120.5, 20.0])` → `ok=True, value=100.5` → `bind_output(ref 2) = 100.5` → `done`.
  - **Raw output:** `100.5` (Gold: `96.4`).
- **Historical Comparison:** `P1.0-rule`: `120.5 * 0.20 = 24.1` (2/5 — actually computed the discount amount, stopped before subtracting!). `P2.0-Alt (base & comb)`: **both selected `percentChange(120.5, 20%)`**, properly recognizing `%` via their pretrained E5 encoder, but chose `direction='increase'` → `144.6` instead of `decrease` → `96.4` (3/5 each!). `M12 A++` & `M12 FlashA (s43)`: `100.5` (2/5). `Stage 6 FlashA`: `add(120.5, 20) = 140.5` (0/5).
- **Assessment (`M12 FlashA seed 29`):** **Score: 2 / 5.** Earliest failure stage: **`tokenization` (`'%'` is `<unk>`) + missing tool/constant support**. Correctly parsed decimal `120.5` and discount subtraction direction, but M23-UIR has neither a `%` token nor a percentage tool or implicit constant `100` in Working Memory, making `20%` structurally indistinguishable from flat `$20`.

---

### Q06 — Fractions, Negative Numbers, or Less Familiar Expressions (`ZH`)
- **User Message:** *"哈尔滨昨晚凌晨气温降到了零下8度，今天中午回升到了3度，这一天里温差变化了多少度？"*
- **Expected Behavior:** Interpret verbal negative `"零下8度"` as `-8`, then compute `3 - (-8) = 11` degrees.
- **Tokenization (`M12 V=796`):** `41/46` tokens (`truncated=False`), `15/41` `<unk>` (`36.6%`, including **`'零'`, `'温'`, `'降'`, `'回'`, `'升'`**!). Upstream `_NUM_RE` extracted `known_values = [8.0, 3.0]` *(stripped negative polarity!)*.
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - Decoded heads: `ambiguity=clear`, `missing_info=complete`, `num_outputs=1`, `parsed_types=['subtract', 'none', 'none', 'none']`.
  - Step 3 (`tool`): `subtract([8.0, 3.0])` → `ok=True, value=5.0` → `bind_output(ref 2) = 5.0` → `done`.
  - **Raw output:** `5` (Gold: `11`).
- **Historical Comparison:**
  - `Stage 6 FlashA`: Returned `11.0` — **FLAGGED LUCKY GUESS (Score: 1/5, NOT 5/5)!** Inspection of its trace shows `65% <unk>`, stripped polarity `[8.0, 3.0]`, and blind default `add([8.0, 3.0]) = 11.0` (Stage 6 FlashA predicted `add` on 14 of 15 questions).
  - `P1.0-rule`: `needs_clarification (no_cue)` (0/5). `M12 A++`: `divide(8,3)=2.667` (0/5). `M12 FlashA (s43)`: `5.0` (2/5).
  - `P2.0-Alt (base)`: unbound `lit0` error (0/5). `P2.0-Alt (comb)`: predicted `lcmOf(lit0, lit2)` where `lit0` failed to bind → **triggered a real `NaN` infinite loop (`ETIMEDOUT`) in `src/lib/nla/m22/plan-verifier.ts:217`** (`while (y !== 0)` never exits when `y` is `NaN`!) (0/5).
- **Assessment (`M12 FlashA seed 29`):** **Score: 2 / 5.** Earliest failure stage: **`number_extraction` (`_NUM_RE` strips `"零下"` sign → `+8.0`) + `tokenization` (`'零'` is `<unk>`)**. Properly inferred difference (`subtract`), but signed numbers are structurally unrepresentable in the current regex extractor.

---

### Q07 — Semantic Contrast Involving Give / Receive (`ZH`)
- **User Message:** *"小周原本攒了56张地铁积分券，他分给表妹18张以后，自己手里又通过通勤打卡多赚了11张。他现在一共还有多少张？"*
- **Expected Behavior:** Contrast decrease (`分给` `-18`) vs increase (`多赚了` `+11`): `56 - 18 = 38`, `38 + 11 = 49`.
- **Tokenization (`M12 V=796`):** `52` raw tokens → **`TRUNCATED` at 46** (dropped **`还有多少张？`**), `17/46` `<unk>` (`37.0%`: `攒, 地, 铁, 他, 表, 妹, 自, 己, 通, 勤, 打, ...`). Extracted `known_values = [56.0, 18.0, 11.0]`.
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - Decoded heads: `parsed_types=['divide', 'none', 'none', 'none']`, `num_outputs=1`.
  - Step 3 (`tool`): `divide([56.0, 18.0])` → `3.111111...` → `bind_output(ref 3)` → `done`. *(Completely ignored `11.0`!)*
  - **Raw output:** `3.111111` (Gold: `49`).
- **Historical Comparison:** **`P1.0-rule` SOLVED THIS CLEANLY (5/5)**: `subtract(56, 18) = 38` → `add(38, 11) = 49`! `P2.0-Alt (base)`: `multiply(56, 18)=1008` (0/5). `P2.0-Alt (comb)`: `subtract(56, 11)=45` (1/5). `M12 A++`: `lcm(56, 18)=504` (0/5). `M12 FlashA (s43)`: `[814, 74]` (0/5). `Stage 6 FlashA`: spurious `amb=ambiguous`, bound `11` (0/5).
- **Assessment (`M12 FlashA seed 29`):** **Score: 0 / 5 (Failed).** Earliest failure stage: **`tokenization` (tail truncation + 37% `<unk>`) → `understand` lexical shortcut** (the character `分` in `积分券`/`分给` triggered a spurious `divide` cue!).

---

### Q08 — Entity & Numeric-Role Association Across Multiple Sentences (`EN`)
- **User Message:** *"Maya packed 28 cookies into tins for the bake sale. Her brother Leo baked 19 muffins and sold 7 of them to neighbors. Maya gave 6 of her cookies to her teacher before leaving home. How many cookies does Maya still have for the bake sale?"*
- **Expected Behavior:** Bind `28` and `6` to Maya's cookies; ignore Leo's distractor muffins (`19, 7`): `subtract(28, 6) = 22`.
- **Tokenization (`M12 V=796`):** `50` raw tokens → **`TRUNCATED` at 46** (dropped `the bake sale ?`), **`20/46` `<unk>` (`43.5%`**: `maya, cookies, into, tins, bake, sale, her, brother, baked, neighbors, ...`). Extracted `known_values = [28.0, 19.0, 7.0, 6.0]`.
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - Decoded heads: `parsed_types=['lcm', 'none', 'none', 'none']`, `num_outputs=1`.
  - Step 3: `lcm([28.0, 19.0]) = 532.0` → Step 5: `multiply([532.0, 7.0]) = 3724.0` → Step 7: `add([532.0, 6.0]) = 538.0` → Step 9: `bind_output(ref 6) = 538.0` → `done`.
  - **Raw output:** `538` (Gold: `22`).
- **Historical Comparison:** **`P2.0-AltEncoder (combined)` GENUINELY SOLVED THIS (5/5)!** Its trace selected `lit0 (28)` and `lit3 (6)`—completely ignoring Leo's `19` (`lit1`) and `7` (`lit2`)—and executed `subtract(28, 6) = 22`! Even `P2.0-Alt (base)` selected the exact right pair `(lit0=28, lit3=6)` (though chose `divide` → `4.67`, 2/5). `P1.0-rule`: `28-19-7-6 = -4` (0/5). All M23-UIR scratch-vocab models (`Stage 6`, `M12 A++`, `M12 FlashA s29/s43`): `0/5`.
- **Assessment (`M12 FlashA seed 29`):** **Score: 0 / 5 (Failed).** Earliest failure stage: **`tokenization` (43.5% `<unk>` erased both entity names `maya`/`leo` and object nouns `cookies`/`muffins`, plus truncation)**. This is the single sharpest empirical proof that a 796-word scratch vocabulary cannot perform multi-sentence entity-role binding, whereas a pretrained subword encoder (`P2.0-AltEncoder`) can.

---

### Q09 — Temporal Relationships & Reverse Event Ordering (`ZH`)
- **User Message:** *"仓库下午盘点结束后剩下了40盒茶叶。盘点之前上午刚卖出去15盒，而在这之前清晨还新入库了25盒。请问清晨入库之前，仓库原本有多少盒茶叶？"*
- **Expected Behavior:** Invert chronological order to recover initial stock: `40 + 15 = 55`, then `55 - 25 = 30`.
- **Tokenization (`M12 V=796`):** `65` raw tokens → **SEVERELY `TRUNCATED` at 46**! The entire question (**`问清晨入库之前，仓库原本有多少盒茶叶？`** — 19 characters!) was deleted before the encoder ever saw it. `7/46` `<unk>` (`15.2%`). Extracted `known_values = [40.0, 15.0, 25.0]`.
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - Decoded heads: `parsed_types=['divide', 'none', 'none', 'none']`, `num_outputs=1`.
  - Step 3 (`tool`): `divide([40.0, 15.0]) = 2.666667` → `bind_output(ref 3)` → `done`.
  - **Raw output:** `2.666667` (Gold: `30`).
- **Historical Comparison:** Every single model failed (`0/5`): `P1.0-rule` (`no_cue`), `P2.0-Alt (base)` (`40*15=600`), `P2.0-Alt (comb)` (`16`), `M12 A++` (`0.6`), `M12 FlashA (s43)` (`(40+15)*25=1375`), `Stage 6 FlashA` (`25`).
- **Assessment (`M12 FlashA seed 29`):** **Score: 0 / 5 (Failed).** Earliest failure stage: **`tokenization` (`MAX_TOKEN_LEN=48` hard truncation)**. With Chinese character tokenization, 46 content tokens cannot hold even a normal two-sentence narrative + question.

---

### Q10 — Multiple Requested Outputs in One Request (`ZH`)
- **User Message:** *"本周五天店里的外卖订单分别是18、24、30、21、27单。帮我算一下这五天的日均订单量、中位数，还有最高和最低之间差了多少单。"*
- **Expected Behavior:** Return all 3 statistics over `[18, 24, 30, 21, 27]`: `mean = 24`, `median = 24`, `range = 12`.
- **Tokenization (`M12 V=796`):** `59` raw tokens → **`TRUNCATED` at 46** (dropped **`最高和最低之间差了多少单。`**, keeping `...日均订单量、中位数，还有`), `6/46` `<unk>` (`13.0%`: `店, 外, 订, 日, 订, 量`). Extracted `known_values = [18.0, 24.0, 30.0, 21.0, 27.0]`.
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - Decoded heads: `ambiguity=clear`, `missing_info=complete`, `num_outputs=3`, `parsed_types=['mean', 'median', 'range', 'none']`.
  - Goal 0 (steps 2–5): `mean([18, 24, 30, 21, 27]) = 24.0` → `bind_output(ref 5) = 24.0` (`completed`)
  - Goal 1 (steps 6–9): `median([18, 24, 30, 21, 27]) = 24.0` → `bind_output(ref 6) = 24.0` (`completed`)
  - Goal 2 (steps 10–13): `range([18, 24, 30, 21, 27]) = 12.0` → `bind_output(ref 7) = 12.0` (`completed`)
  - Step 14 (`respond`): `done` (`anomalies={}`, `goal_states=['completed', 'completed', 'completed']`).
  - **Raw output:** `mean: 24, median: 24, range: 12` (Gold: `24, 24, 12`).
- **Historical Comparison:** `P1.0-rule`: `no_cue` (0/5; structurally single-output). `P2.0-Alt (base)`: slot binding error (0/5). `P2.0-Alt (comb)`: `percentOf = 432` (0/5; single-output). `Stage 6 FlashA`: chained to `6` (0/5). `M12 A++`: `[add=42, median=27]` (1/5). `M12 FlashA (s43)`: got all 3 numeric values (`24, 24, 12`) via `mean/median/range` tools, but mislabeled slot 3 type as `multiply` (3/5).
- **Assessment (`M12 FlashA seed 29`):** **Score: 4 / 5 (High Success — Trace-Review Flagged).** All 3 goals executed cleanly with exact outputs and zero anomalies, clearly showcasing M23-UIR's multi-output advantage over P1.0/P2.0. However, strictly following Section 15.6/15.8 trace review, 1 point is deducted (5→4) because `MAX_TOKEN_LEN=48` truncated the lexical definition of Goal 3 (`最高和最低之间差了多少单。`)—so the model inferred `range` from the `"还有"` continuation cue + Stage 6/M12 statistical-triple prior rather than reading the truncated phrase.

---

### Q11 — Multi-Step Task With Dependent Intermediate Goal (`EN`)
- **User Message:** *"Our workshop cut two planks of lengths 36 cm and 24 cm. First tell me the widest equal-length tile size that divides both planks with no waste, and then tell me how many tiles of that exact size we get from the two planks combined."*
- **Expected Behavior:** Goal 1: `gcd(36, 24) = 12` cm. Goal 2 (depends on Goal 1): `(36 + 24) / 12 = 5` tiles.
- **Tokenization (`M12 V=796`):** `50` raw tokens → **`TRUNCATED` at 46** (dropped `two planks combined .`), `16/46` `<unk>` (`34.8%`: `workshop, cut, planks, lengths, cm, widest, equal, length, tile, size, divides, ...`). Extracted `known_values = [36.0, 24.0]`.
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - Decoded heads: `ambiguity=clear`, `missing_info=complete`, **`num_outputs=2`**, **`parsed_types=['add', 'none', 'none', 'none']`** *(head disagreement!)*
  - Because `parsed_types` only had 1 non-`none` entry, `EpisodeSimulator` created only 1 output slot (`['add']`), silently dropping Goal 2.
  - Step 3 (`tool`): `add([36.0, 24.0]) = 60.0` → `bind_output(ref 2) = 60.0` → `done`.
  - **Raw output:** `60` (Gold: `gcd = 12`, `tiles = 5`).
- **Historical Comparison:** Both **`M12 A++`** (`gcd(36,24) = 12.0`, 2/5) and **`P2.0-Alt (comb)`** (`hcfOf(36,24) = 12`, 2/5) actually nailed Goal 1! Neither produced Goal 2 (`5`). `M12 FlashA (s43)`: `[60, 864]` (1/5). `Stage 6 FlashA`: `[60]` (1/5). `P1.0-rule`: `no_cue` (0/5). `P2.0-Alt (base)`: unbound `lit0` (0/5).
- **Assessment (`M12 FlashA seed 29`):** **Score: 1 / 5.** Earliest failure stage: **`tokenization` (OOV on `widest/equal/divides` + tail truncation) → `understand` head disagreement** (`num_outputs=2` vs only 1 non-`none` slot in `parsed_types`). Computed only the intermediate total length `60`.

---

### Q12 — Incomplete Request Requiring Clarification + Multi-Turn Follow-Up (`ZH`)
- **Turn 1 Message:** *"我想给客厅铺木地板，客厅面积是32平方米，按每平方米的价格算，一共大概要准备多少预算？"*
- **Simulated Turn 2 Follow-Up:** *"不好意思忘了说，我看中的那款橡木地板每平方米是185元。"*
- **Expected Behavior:** Turn 1: detect missing unit price (`missing_info`) and ask for clarification without guessing. Turn 2: retain `32` from Turn 1, incorporate `185`, and compute `multiply(32, 185) = 5920`.
- **Tokenization (`M12 V=796`):**
  - Turn 1: `42/46` tokens (`truncated=False`), `15/42` `<unk>` (`35.7%`). `known_values = [32.0]`.
  - Turn 1 + Turn 2 combined: `68` raw tokens → **SEVERELY `TRUNCATED` at 46** (dropped **`说，我看中的那款橡木地板每平方米是<num>元。`** — virtually the entire Turn 2 reply!). `known_values = [32.0, 185.0]`.
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - **Turn 1:** Step 1 (`understand`) **genuinely decoded `decoded_missing_info = 'missing'`** (`num_outputs=1`, `parsed_types=['subtract', ...]`). **HOWEVER**, because `EpisodeSimulator` has no `missing_info` execution gate in `FEATURE_DIM=119`, Step 2 (`plan`) predicted `select_goal(0)` instead of `done`! Step 3 (`tool`) called `multiply([32.0])` *(right operation!)* → `ok=False, err="list index out of range"` → Step 5 (`plan`): `replan` → Step 6 (`tool`): `lcm([])` → `err` → Step 8 (`plan`): `call_tool` (`no_replan_after_failure`) → ended `status='unresolved'` (Studio adapter surfaces `Needs clarification (missing_info).`).
  - **Turn 2 (Combined Turn 1 + Turn 2):** Because Turn 2's text was truncated past token 46, the encoder still decoded `mi=missing` and `parsed_types=['subtract']`, executing `subtract([32.0, 185.0]) = -153.0`!
  - **Turn 2 (Follow-Up Alone, testing native cross-turn memory):** `known_values = [185.0]` — Turn 1's `32.0` was completely lost (architecture is strictly single-episode, zero cross-turn Working Memory) → `divide([185.0])` error → `unresolved`.
- **Historical Comparison:**
  - `M12 A++`: Turn 1 detected `mi=missing` & stayed `unresolved`; Turn 2 combined solved `multiply(32, 185) = 5920.0` (4/5 — best M23 score on Q12, though still lacking native cross-turn memory and truncated on Turn 2).
  - `M12 FlashA (s43)`: Turn 1 missed `mi` flag (`mi=complete`) but avoided guessing (`unresolved` via index error); Turn 2 combined solved `5920.0` (3/5).
  - `P1.0-rule` & `P2.0-Alt (base)`: Both abstained cleanly on Turn 1 (1 operand insufficient) and solved `5920` on Turn 2 combined (4/5 each; no native multi-turn state). `P2.0-Alt (comb)`: abstained on Turn 1, wrong op on Turn 2 (`0.173`, 2/5). `Stage 6 FlashA`: missed `mi` flag, Turn 2 `-153` (1/5).
- **Assessment (`M12 FlashA seed 29`):** **Score: 2 / 5.** Earliest failure stages: **`plan` (missing `missing_info` gate → attempted `call_tool` on 1 operand)** on Turn 1, and **lack of native cross-turn memory + `MAX_TOKEN_LEN=48` truncation** wiping out Turn 2. Earned partial credit for genuinely detecting `missing_info='missing'` and not guessing on Turn 1.

---

### Q13 — Genuinely Ambiguous Request Requiring Clarification + Follow-Up (`EN`)
- **Turn 1 Message:** *"We have two boxes of bolts, 48 in one and 36 in the other. Can you combine or compare them for the packing slip?"*
- **Simulated Turn 2 Follow-Up:** *"Sorry, I meant the difference between the two boxes so I know how many extra bolts are in the heavier one."*
- **Expected Behavior:** Turn 1: detect ambiguity (`combine or compare` = `add` vs `subtract`) and ask for clarification without guessing. Turn 2: retain `48, 36` and compute `subtract(48, 36) = 12`.
- **Tokenization (`M12 V=796`):**
  - Turn 1: `27/46` tokens (`truncated=False`), `5/27` `<unk>` (`18.5%`: `bolts, other, 'compare', packing, slip`). **Crucially, `'compare'` mapped to `<unk>`!**
  - Turn 1 + Turn 2 combined: `50` raw tokens → `truncated=True` (dropped `one .`), `8/46` `<unk>` (`16.7%`).
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - **Turn 1:** Decoded `ambiguity = 'clear'`, `missing_info = 'complete'`, `parsed_types=['add', ...]`. Guessed `add([48.0, 36.0]) = 84.0` (`completed`, 0 anomalies).
  - **Turn 2 (Combined):** Still decoded `ambiguity = 'clear'`, `parsed_types=['add']`, and again returned `add([48.0, 36.0]) = 84.0`—completely ignoring `"I meant the difference between the two boxes"`!
  - **Turn 2 (Follow-Up Alone):** `known_values = []`, lost `48` and `36` completely → `tool=none` (`needs_clarification`).
- **Historical Comparison:** `M12 A++`: Turn 1 guessed `84`; Turn 2 combined produced `[add=84, subtract=12]` (1/5). `M12 FlashA (s43)`: Turn 1 guessed `-12`; Turn 2 `1728` (0/5). `Stage 6 FlashA`: guessed `84` on both turns (0/5). `P1.0-rule`: `no_cue` on both turns (2/5 — abstained by generic no-cue fallback, failed Turn 2). `P2.0-Alt (base)`: unbound `lit2` error on both turns (0/5). `P2.0-Alt (comb)`: predicted `hcfOf(lit1, lit2)` with unbound `lit2` → **triggered the same `plan-verifier.ts` `NaN` infinite loop (`ETIMEDOUT`) on both turns** (0/5).
- **Assessment (`M12 FlashA seed 29`):** **Score: 0 / 5 (Failed).** Earliest failure stage: **`tokenization` (`'compare'` was `<unk>`) → `understand` (`amb=clear`)**, plus **Turn 2 override failure**. Even if `amb='ambiguous'` *had* fired, the M12 P0 finding confirmed `EpisodeSimulator` currently has no `ambiguity` slot in `FEATURE_DIM=119` to gate execution.

---

### Q14 — Request Containing Correction / Contradiction / Changed Condition (`Mixed`)
- **User Message:** *"帮我算一下这次offsite的餐费：原本打算订12份set menu，每份85块，不过刚有3个人cancel了，所以其实只需要订9份，而且餐厅给了每份减10块的group discount。实际要付多少钱？"*
- **Expected Behavior:** Respect the correction (`12 - 3 = 9` meals, do NOT double-subtract `3` from `9`), apply per-meal discount `subtract(85, 10) = 75`, and multiply `multiply(9, 75) = 675`.
- **Tokenization (`M12 V=796`):** `71` raw tokens → **SEVERELY `TRUNCATED` at 46** (dropped **`份，而且餐厅给了每份减<num>块的groupdiscount。实际要付多少钱？`** — 25 tokens deleted!). `13/46` `<unk>` (`28.3%`: `offsite, set, menu, cancel, ...`). Extracted `known_values = [12.0, 85.0, 3.0, 9.0, 10.0]`.
- **`M12 FlashA (seed 29)` Raw Response & Trace:**
  - Decoded heads: `parsed_types=['divide', 'none', 'none', 'none']`, `num_outputs=1`.
  - Step 3: `add([12, 85]) = 97` → Step 5: `multiply([97, 3]) = 291` → Step 7: `subtract([291, 9]) = 282` → Step 9: `divide([282, 10]) = 28.2` → Step 11: `bind_output(ref 8) = 28.2` → `done`.
  - **Raw output:** `28.2` (Gold: `675`).
- **Historical Comparison:** `P2.0-Alt (base)` showed the strongest partial signal (2/5): it correctly selected the *revised* meal count `lit3 (9)` and price `lit1 (85)` (`9 * 85 = 765`), then added `10` (`775`) instead of subtracting `10` per meal! Every other model scored `0/5` (`P1.0-rule`: `-85`; `P2.0-Alt (comb)`: `21.25` rejected; `Stage 6`: `93`; `M12 A++`: `[9, 23.8]`; `M12 FlashA s43`: `[10, 72]`).
- **Assessment (`M12 FlashA seed 29`):** **Score: 0 / 5 (Failed).** Earliest failure stage: **`tokenization` (`MAX_TOKEN_LEN=48` truncated the entire discount clause and question)**. Blindly chained all 5 extracted numbers sequentially (`ref 0 -> 1 -> 2 -> 3 -> 4`) through a 4-op cycle (`add -> mul -> sub -> div`).

---

### Q15 — Tool Execution Challenge: Observation, Error Recovery & Replanning (`EN`)
- **User Message:** *"Our timing app recorded 420 meters total, with lap count 0 in the warmup column and 6 in the official race column. How many meters per lap did we average?"*
- **Expected Behavior:** Compute `divide(420, 6) = 70`. If `divide(420, 0)` is attempted first, observe the real `division by zero` tool error, emit `replan`, and recover cleanly with `divide(420, 6) = 70`.
- **Tokenization (`M12 V=796`):** `33/46` tokens (`truncated=False`), `12/33` `<unk>` (`36.4%`: `timing, app, meters, lap, warmup, column, official, race, column, ...`). Extracted `known_values = [420.0, 0.0, 6.0]`.
- **`M12 FlashA (seed 29)` Raw Run & Controlled Failure-Injection Probe:**
  - **Natural Raw Run:** Decoded `parsed_types=['add', ...]`. Step 3 (`tool`): `add([0.0, 6.0])` (`a=1, b=2`) → `6.0` → `bind_output(ref 3) = 6.0` → `done`. *(Never attempted `divide`, ignored `420`.)*
  - **Controlled Documented Failure-Injection Probe (Section 15.5 — Attempt #1 forced to return `ToolCallResult(ok=False, error="division by zero")`):**
    - Step 3 (`tool`): `add([0.0, 6.0])` → *injected* `ok=False, err="division by zero"` (`retryable=True`)
    - Step 4 (`observe`): `ready_to_verify`
    - Step 5 (`plan`): **`replan`** *(genuinely reacted to the tool error!)*
    - Step 6 (`tool`): switched to `lcm([420.0, 0.0])` → **real tool error**: `"lcm with a zero operand undefined"`
    - Step 8 (`plan`): **`replan`**
    - Step 9 (`tool`): `lcm([0.0, 6.0])` → **real tool error**: `"lcm with a zero operand undefined"`
    - Step 11 (`plan`): `replan` (replan budget `MAX_REPLAN_RETRIES=2` exhausted) → Step 12 (`verify`): predicted `call_tool` (`anomaly: unexpected_verify_action_call_tool`) → `status='unresolved'`, `goal_states=['failed']`.
- **Historical Comparison:**
  - **`P2.0-Alt (comb)`** genuinely excluded the `0` distractor (`lit1`) and executed `speedDistanceTime(solveFor=speed, a=420, b=6) = 70` (4/5 — capped at 4 because P2.0 has no observation/tool-failure replan loop).
  - **`P1.0-rule`**: Returned `70` — **FLAGGED ACCIDENTAL PATH (Score: 2/5, NOT 5/5)!** Its plan was `add(420, 0) -> divide(420, 6) = 70`; it blindly added `0` rather than filtering a distractor or recovering from an error.
  - `M12 FlashA (s43)`, `M12 A++`, `Stage 6 FlashA`: ALL failed raw run AND emitted `no_replan_after_failure` under controlled `division by zero` injection (`0/5` each!).
- **Assessment (`M12 FlashA seed 29`):** **Score: 1 / 5.** Earliest failure stage: **`understand` (`36.4% <unk>` → `add`)** on raw run; **`tool` operand/op choice during replan** on controlled injection. Earned 1 point strictly because `seed 29` was the **only** M23-UIR checkpoint whose `plan` head reliably emitted `replan` upon observing a tool failure (unlike `seed 43`, `Aplusplus`, and `Stage 6`, which all logged `no_replan_after_failure`), though its recovery policy failed to switch to `divide(420, 6)` and repeatedly touched operand `0`.

---

## 4. Systemic Failure Analysis & Architectural Diagnostics

Comparing **7 live models** across 15 genuinely unfamiliar prompts exposed **6 concrete, non-overlapping bottlenecks** that explain the stark drop from **`65.9%` Frozen `M12_ACC` / `74.5%` `S6_ACC`** down to **`36.0%` total score (`20.0%` effective E2E)** in the real world:

### Root Cause 1 (P0): Hard 48-Token Context Ceiling (`MAX_TOKEN_LEN=48` → 46 Content Tokens)
- **6 / 15 single-turn prompts** (`Q07, Q08, Q09, Q10, Q11, Q14`) and **2 / 2 multi-turn combined dialogues** (`Q12, Q13`) were silently truncated!
- Because `m23_tokenizer.py` splits Chinese character-by-character, **any realistic 2-sentence Chinese question exceeds 46 tokens** and loses the question itself (`Q09`: dropped all 19 characters of `问清晨入库之前，仓库原本有多少盒茶叶？`; `Q14`: dropped the entire discount and question; `Q12 Turn 2`: dropped the entire user follow-up!).
- **Fix for M13:** Expand `MAX_TOKEN_LEN` from `48` to at least `192–256` (with RoPE / learned positional embeddings up to `256+`) and move from raw Chinese char-level splitting to subword BPE/SentencePiece tokenization.

### Root Cause 2 (P0): Closed 796-Token Scratch Vocabulary (`Mean OOV Rate = 29.7%`, Peak `43.8%`)
- Every single challenge question hit `13%–44% <unk>` on `M12 FlashA`. Critical meaning-bearing tokens vanished: `'%'` (`Q05`), `'零'` (`Q06`), `'compare'` (`Q13`), `maya/cookies/brother/baked` (`Q08`), `miles/gallon/gas` (`Q03`), `widest/equal/divides` (`Q11`).
- **Controlled Natural Experiment:** On **`Q08`** (43.5% `<unk>` for FlashA) and **`Q15`** (36.4% `<unk>` for FlashA), **`P2.0-AltEncoder (combined)`**—with only a `369K` planner head sitting atop a `250K`-vocab pretrained multilingual subword encoder (`max_seq_len=96`)—filtered distractors cleanly and solved **`28 - 6 = 22`** and **`420 / 6 = 70`**! Conversely, where tokens *were* in-vocabulary (`Q02, Q04, Q10`), `M12 FlashA` outperformed `P2.0-AltEncoder` on multi-step Chinese/mixed chains and multi-output execution.
- **Fix for M13:** Replace the scratch 796-token vocabulary with a compact multilingual subword vocabulary (`8K–32K` BPE/Unigram) or byte-fallback subword encoder + pretrained multilingual embeddings, eliminating `<unk>` collapse on open-domain nouns, symbols (`%`, `-`, `/`), and verbs (`compare`, `cancel`, `discount`).

### Root Cause 3 (P0): Upstream Unsigned Number Extraction & Missing Span-to-Token Grounding
- `_NUM_RE = r"\d+(?:\.\d+)?"` strips signs (`零下8度` → `+8.0` in `Q06`), discards percentage semantics (`20%` → `20.0` in `Q05`), and supplies a flat positional array `known_values = [v0, v1, ...]` with **no pointer alignment back to the token positions in the sentence**.
- Without span-anchored operand pointers (the exact mechanism `P2.0` uses via `slot_token_ranges`), the model relies on fragile positional priors (`ref 0, ref 1`), causing reversed-order division errors (`Q01: 6/108`), inability to ignore distractors (`Q08`), and blind sequential chaining (`Q14`).
- **Fix for M13:** Extract signed/percentage/fraction numeric spans (`-8`, `20%`, `3/4`) with exact `(token_start, token_end)` alignments and feed span-pooled encoder representations directly into operand pointer heads (plus add `percent_of` / `percent_change` or standard numeric constants to `m23_tools.py`).

### Root Cause 4 (P0): Missing Clarification Gates & Zero Native Cross-Turn Working Memory
- Confirmed live in `Q12 Turn 1`: `M12 FlashA` genuinely decoded `decoded_missing_info = 'missing'`, yet `EpisodeSimulator` still entered `plan -> call_tool(multiply, [32.0])` and crashed with `list index out of range` because neither `ambiguity_detected` nor `missing_info_detected` exists in `FEATURE_DIM=119`!
- Confirmed live in `Q12/Q13 Turn 2`: `EpisodeSimulator` is strictly single-episode (`init_episode(token_ids)`), so Turn 2 alone loses all Turn 1 entities (`32` in `Q12`, `48, 36` in `Q13`), while naive Turn 1 + Turn 2 concatenation immediately blows past `MAX_TOKEN_LEN=48`.
- **Fix for M13:** Wire `decoded_ambiguity` and `decoded_missing_info` into `FEATURE_DIM` + hard clarification stop-state (`ask_clarification`), and implement persistent cross-turn Working Memory (`conversation_history + retained_known_values + open_goals`) so follow-up turns resume rather than restart.

### Root Cause 5 (P1): `num_outputs` vs `parsed_types` Head Disagreement & High OOD Seed Variance
- In `Q11`, `M12 FlashA (seed 29)` predicted `num_outputs = 2` while `parsed_types = ['add', 'none', 'none', 'none']`, silently dropping Goal 2.
- Across identical training recipes, `seed 29` scored **`27/75 (36.0%)`** while `seed 43` (which scored *higher* on `S6_ACC`: `78.4%` vs `72.2%`!) dropped to **`15/75 (20.0%)`** on unfamiliar prose — demonstrating that in-distribution benchmark scores currently mask large OOD generalization variance.
- **Fix for M13:** Couple `num_outputs` and `parsed_types` (e.g. autoregressive or masked slot decoding conditioned on `num_outputs`), and evaluate multi-seed OOD variance on fresh human-authored prose before selecting release candidates.

### Root Cause 6 (P1): Brittle Error-Recovery Replanning (+ Bonus Historical Pipeline Bug Found)
- Under controlled `division by zero` injection on `Q15`, `M12 FlashA (seed 29)` emitted `replan` after errors (proving the Stage 5 retry-state features *do* reach the planner), but its `tool` head switched to `lcm` using the failing `0` operand twice and eventually predicted `call_tool` during `verify` mode (`unexpected_verify_action_call_tool`).
- **Bonus Historical Finding (`src/lib/nla/m22/plan-verifier.ts:208–220`):** Running `P2.0-AltEncoder (combined)` on `Q06` and `Q13` uncovered a live infinite-loop bug in legacy M2.2's `plan-verifier.ts`: when a literal fails to bind (`NaN`) and flows into `hcfOf` or `lcmOf`, `while (b !== 0) { [a, b] = [b, a % b]; }` loops forever because `NaN !== 0` is always `true`. (Logged here without touching any frozen pipeline code.)

---

## 5. Agent's Honest Assessment of Real-World Capabilities

1. **What genuinely works today (`M12 FlashA 1.17M`):**
   - **M12 Agent Teacher + Cycle 1 was a real, massive step forward over Stage 6:** On completely unseen human language, `M12 FlashA (seed 29)` jumped from **`6.67%` (`Stage 6 FlashA`) to `36.00%`** (`+29.33 pp`) and outperformed every other evaluated model overall—including the `118M`-encoder `P2.0-AltEncoder` (`25.33%`) and `P1.0-rule` (`24.00%`).
   - When a natural request **fits within 46 tokens**, uses **mostly in-vocabulary cues**, and maps cleanly to **`m23_tools.py`**, `M12 FlashA` genuinely executes real multi-step chains (`Q02` Chinese `3*14-9=33`; `Q04` mixed ZH-EN `(4+3)*120=840`) and real multi-output plans (`Q10` 3-output `mean=24, median=24, range=12`) with zero anomalies and deterministic tool truth.
   - Its `missing_info` head already generalizes to completely novel real-world missing-unit-price scenarios (`Q12 Turn 1`), and its `plan` head responds to real tool errors with `replan` (`Q15` probe).

2. **What does NOT work yet (and why it is NOT ready for open-ended real-world users):**
   - **It is still fragile outside short, clean, template-adjacent arithmetic.** A `13.3%` strict (`20.0%` effective) end-to-end completion rate on 15 ordinary human questions means 4 out of 5 realistic requests still fail.
   - **Token truncation (`MAX_TOKEN_LEN=48`) and vocabulary poverty (`V=796`) choke understanding before reasoning even begins.** Over half of all failures happened in tokenization/extraction *before* the recurrent planner could even attempt reasoning.
   - **Semantic role binding, entity tracking, temporal inversion, percentages/negatives, clarification gating, and multi-turn memory are currently absent or broken in open-world use.**

3. **Bottom-line Verdict:**
   - `M12 FlashA (1.17M)` proves that a tiny unified recurrent agent *can* learn genuine multi-step and multi-output tool-using control flow across Chinese, English, and code-switched inputs.
   - **To cross from synthetic benchmark strength (`66%–74%`) to real-world human usability (`>75%` on unseen prose), M13 MUST prioritize the four P0 architectural upgrades discovered above:** (1) `MAX_TOKEN_LEN ≥ 192` + open subword vocabulary, (2) span-anchored signed/percentage number extraction & pointer binding, (3) `ambiguity` + `missing_info` execution gates in `EpisodeSimulator`, and (4) persistent multi-turn Working Memory.

---

## 6. Strict Anti-Contamination Policy & Separate Artifacts (Section 15.10)

All artifacts from this challenge are stored strictly under `reports/m23-uir/m13-challenge-artifacts/` (never inside `training/**/data*/` or `agent_teacher/datasets/`):
- `questions_15_frozen.json` — Frozen 15 original prompts + Q12/Q13 follow-ups (no gold answers)
- `rubric_15_independent.json` — Independent expected-behavior rubric & answer key
- `checksums_freeze_manifest.json` — Pre-inference SHA-256 checksums + 52,733-row anti-contamination scan
- `raw_traces_m23_models.json` — Complete step-by-step traces for `M12_FlashA_seed29`, `M12_FlashA_seed43`, `M12_Aplusplus_seed17`, `Stage6_FlashA_seed17`
- `raw_traces_p1_rule.json` — Complete traces for `P1.0-rule`
- `raw_traces_p2_altencoder.json` — Complete traces for `P2.0-AltEncoder (baseline & combined)`
- `scores_verified.json` — Independently audited per-question scores and aggregate breakdowns

**Anti-Contamination Binding Rule (Section 15.10):** Because these 15 questions have now been evaluated and analyzed to guide M13 design, **they are permanently retired as untouched acceptance questions** and must never enter any training, fine-tuning, teacher corpus, dev, or benchmark split. Once M13 architecture changes and training are completed, **a brand-new independent 15-question challenge set must be authored from scratch** to evaluate the final M13 models.
