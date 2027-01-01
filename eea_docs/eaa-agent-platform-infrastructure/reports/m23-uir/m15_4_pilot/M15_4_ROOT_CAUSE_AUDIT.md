# M15.4 Pilot — Root Cause Audit (Part 0 & Part 1)

**Experiment Window Start**: `2026-12-03T19:22:01Z`  
**Status**: **VERIFIED** (code inspection + live trace reproduction on frozen checkpoints)

---

## 1. Part 0 — Existing Model & Environment Verification

| Component | Path / Status | Notes |
|---|---|---|
| **M15.3 C4 (seeds 17, 29, 43)** | `training/nla/m23-uir/m15_3/checkpoints/M15_3_C4-seed{17,29,43}.pt` | **VERIFIED** (`3,976,472` params each, untouched) |
| **M15.2 B4** | `training/nla/m23-uir/m15_3/checkpoints/baselines/M15_2_B4-seed{17,29,43}.pt` | **VERIFIED** (untouched) |
| **U3.1 (`eea-u3.1-cot`)** | `training/nla/m23-uir/m14/stage2/checkpoints/E5_MicroCoT-seed43.pt` | **VERIFIED** — `src/lib/eaa/contracts.ts` aliases `eea-u3.1-cot` to frozen M14 Stage 2 `E5_MicroCoT-seed43.pt` (`2,797,093` params; SHA-256 `8ea399f8...`). No separate standalone `u3.1` checkpoint exists outside M14 Stage 2. |
| **Micro-CoT Implementation** | `m14/stage2/micro_cot_model.py`, `m15_3/m15_3_model.py` | **VERIFIED** (`MicroCoTDecoder`, `THINK_REGEX`, `execute_think_plan_detailed`) |
| **Working Memory & Goal Manager** | `m15_3/m15_3_working_memory.py`, `scripts/s6_state.py`, `m15/m15_model.py` | **VERIFIED** (`GoalManager` tracks flat `pending/running/completed/failed` without `depends_on` or `report_to_user`) |
| **Planner & Execution State Machine** | `m15/m15_model.py` (`_run_e5_from_carry`), `m13/m13_decoder.py` | **VERIFIED** (`MAX_OUTPUTS=4`, `decode_understand_heads`) |
| **Final Answer Assembly & Serialization** | `m15_1/m15_1_model.py` (`_extract_e5_answer`), `m15_3/m15_3_model.py` (`run_m15_3_turn`) | **VERIFIED** (root bottleneck identified — drops `outputs[1:]` and intermediate results) |

---

## 2. Part 1 — Earliest Disappearance Point & Forensic Trace Audit

Raw forensic probe traces are archived in `reports/m23-uir/m15_4_pilot/traces/part1_probe_traces.json`.

### Root-Cause Classification Across Categories A–F

| Failure Stage | Status | Concrete Evidence in Frozen M15.3 / M14 Code & Traces |
|---|---|---|
| **A. Goal extraction failure** | **VERIFIED (Primary)** | `E5`'s `decode_understand_heads` (`m13_decoder.py`) predicts `0..4` output *types* only. On **7/10** initial probes (`seq_3step`, `seq_zh`, `multi_3out_en`, `multi_compare`, `seq_interm_and_final`, `partial_fail`, `partial_clarify`) and `e5_two_out_en`, `E5` predicted `num_outputs=0` or `parsed_types=['none']*4` → `final_output_types=[]` (`zero_outputs`), bypassing `GoalManager` entirely. Moreover, `s6_state` / `GoalManager` has **no representation** of `requested_outputs` vs `intermediate_goals` vs `depends_on`. |
| **B. Planning & grounding failure** | **VERIFIED (Primary)** | 1) `extract_grounded_numbers` extracts step index labels (`"Step 1"`, `"Step 2"`) as numeric operands `<num_0>=1.0`, `<num_1>=2.0` (`seq_steps_label`).<br>2) `MicroCoTDecoder` flattens multi-branch & multi-output prompts into one linear chain (`multi_compare`: `add 24 5 ; add 29 18 ; divide 47 7` = `6.7143`; `partial_fail`: `add 24 0 ; subtract 15 9` = `6`).<br>3) On partial missing-info (`partial_clarify`), CoT emits global `abstain`, erasing valid Goal 1 (`24`). |
| **C. Execution failure** | **VERIFIED (Secondary)** | `execute_think_plan_detailed` (`m15_1_model.py`) executes steps into a flat `results: list[float]` without per-goal boundaries, dependency validation, or isolation between independent branches. |
| **D. Completion detection failure** | **VERIFIED (Primary)** | `run_m15_3_turn` (`m15_3_model.py`) has **no independent completion gate**: if scalar `init_val` passes `verify_candidate_invariants_m15_3`, `RETAIN` or `review_cot_verified_override` declares the run `ready` / `cot_plan_preserved` even when `2` or `3` outputs were requested, intermediate steps failed (`partial_fail` returned `6`), or sequential clauses were skipped. |
| **E. Output assembly failure** | **VERIFIED (Primary)** | Even when `E5` **successfully** extracts, plans, and executes all goals (`multi_2out_rect`: `outputs=[40.0, 26.0]`; `multi_2out_en`: `outputs=[64.0, 26.0]`), `_extract_e5_answer` (`m15_1_model.py:419`) hardcodes `return float(outs[0]), st`, **discarding `outputs[1:]`**. Similarly, `execute_think_plan_detailed` (`m15_1_model.py:216`) returns scalar `float(results[-1])`, discarding requested intermediate values (`seq_interm_and_final` computed `[140.0, 280.0]` in `think_trace` but returned only `280`). |
| **F. Training supervision bias** | **VERIFIED (Contributing)** | `E5_MicroCoT` and `M15_3` training trajectories predominantly supervise single-goal scalar `[think] ... [/think] [ans] <scalar> [/ans]` outputs, giving `MicroCoTDecoder` no multi-output or per-goal structural supervision. |

---

## 3. Investigated Failing Traces (Required Fields)

1. **`multi_2out_rect` (E5 succeeded internally, Output Assembly dropped answer #2)**
   - **Original input**: `"一个长方形长 8 cm、宽 5 cm，面积和周长分别是多少？"`
   - **Extracted goals**: E5 extracted `2` (`['multiply', 'add']`); Gold=`2` (`area`, `perimeter`).
   - **Requested output count**: `2` (E5 predicted `2`).
   - **Plan nodes & dependencies**: `g1: multiply(8, 5)`, `g2: add(8, 5) -> add(13, 13)` (independent).
   - **Tool calls & results**: `multiply(8,5)=40.0`, `add(8,5)=13.0`, `add(13,13)=26.0`; `outputs=[40.0, 26.0]`.
   - **Completion decision**: `goal_states=['completed', 'completed']`, `declared_complete=True`, `tool_status='ready'`.
   - **Final serialized response**: `final_answer="40"` (`_extract_e5_answer` returned `outs[0]=40.0`, dropping `26.0`!).
   - **Earliest disappearance point**: **Stage E (`_extract_e5_answer` & `run_m15_3_turn` scalar `final_answer`)**.

2. **`seq_interm_and_final` (CoT computed both, Output Assembly dropped intermediate)**
   - **Original input**: `"Start with 100 credits. Add 40 credits, then double the new total. Return both the intermediate sum after adding and the final doubled total."`
   - **Extracted goals**: E5 `raw_num_outputs=1`, `parsed_types=['none']*4` → `final_output_types=[]`; CoT planned `step add <num_0> <num_1> ; multiply <res_0> <num_2>`.
   - **Requested output count**: `2` (intermediate `140`, final `280`).
   - **Tool calls & results**: CoT `think_trace=[140.0, 280.0]`; E5 `tool_steps=[]`.
   - **Completion decision**: `RETAIN`, `tool_status='cot_plan_preserved'`.
   - **Final serialized response**: `final_answer="280"` (intermediate `140` dropped!).
   - **Earliest disappearance point**: **Stage A/E** (`E5` failed goal extraction; `execute_think_plan_detailed` collapsed `results` to `results[-1]`).

3. **`seq_steps_label` (Step-label grounding pollution + wrong operators)**
   - **Original input**: `"Step 1: subtract 15 from 90. Step 2: divide the difference by 5. Step 3: add 12. What is the final value?"`
   - **Extracted goals**: E5 `['multiply']` (1 goal, wrong op); CoT `step add <num_0> <num_1> ; add <res_0> <num_2> ; multiply <res_1> <num_3> ; subtract <res_2> <num_4>`.
   - **Requested output count**: `1` (sequential depth `3`).
   - **Tool calls & results**: Grounder mapped `"Step 1"`→`1.0`, `"Step 2"`→`2.0`; CoT computed `1+15=16 -> +90=106 -> *2=212 -> -5=207`; E5 computed `20.0`.
   - **Completion decision**: `REVISE_PLAN` -> `review_cot_verified_override` (overrode to `207`, gold `27`).
   - **Earliest disappearance point**: **Stage A/B** (step indices extracted as math operands; sequential clauses not separated).

4. **`multi_3out_en` (Goal extraction & planning collapsed 3 outputs to 1)**
   - **Original input**: `"Given prices 12, 18, and 30, return three numbers: the total sum, the average, and the range."`
   - **Extracted goals**: E5 `raw_num_outputs=0` → `final_output_types=[]`; CoT `step add <num_0> <num_1> ; add <res_0> <num_2> ; divide <res_1> 3`.
   - **Requested output count**: `3` (E5 predicted `0`).
   - **Tool calls & results**: CoT trace `[30.0, 60.0, 20.0]`.
   - **Completion decision**: `RETAIN` (`cot_plan_preserved`), `final_answer="20"` (missing `sum=60` and `range=18`).
   - **Earliest disappearance point**: **Stage A** (`E5` output-count head predicted `0`; CoT generated single-output chain).

5. **`partial_clarify` (Global abstain erased resolvable Goal 1)**
   - **Original input**: `"Alice has 12 apples and Bob has some oranges. Return Alice's doubled apple count and the total fruit count."`
   - **Extracted goals**: E5 `0` (`[]`); CoT `known <num_0> ; missing unknown ; abstain`.
   - **Requested output count**: `2` (`24`, `NEEDS_CLARIFICATION`).
   - **Completion decision**: `RETAIN` (`missing_info`), `final_answer="missing_info"`.
   - **Earliest disappearance point**: **Stage A/B** (missing information on Goal 2 triggered episode-wide abstention instead of isolating Goal 2).
