# NLA M15.16.2.10 — Deep Compositional & Multi-Step Failure Analysis

- **Model Audited:** `CandF_AdaptiveMathWM (CandF_s43.pt)` | **Total Failures Inspected:** `136`

- **Failure Attribution:** `neural = 136`, `evaluation = 0`, `deterministic = 0`


## 1. Root-Cause Audit: Was the 0% Score a Model Limitation or an Evaluator Bug?

- **Train240 Step-Depth Distribution:** `{1: 161, 2: 27, 3: 52}` -> **ZERO 4-step (`depth=4`) examples existed in `MathGround680 Train240`!**

- **Blind OOD160 Step-Depth Distribution:** `{1: 71, 2: 54, 3: 17, 4: 18}` -> Blind OOD pushed 4 families strictly to `+1` depth (`depth 2->3` and `depth 3->4`).

- **Evaluator Audit:** Independent gold `PredMathIR` constructions for all `15/15` `F_Unseen_Composition` and `15/15` `G_Difficulty_4Step` examples executed cleanly via `execute_pred_math_ir` and matched `expected_outputs` (`0` evaluator bugs).

- **Conclusion:** The `0.0000` scores on `F_Unseen_Composition`, `G_Difficulty_4Step`, and the `4` Blind OOD `+1`-depth families are **genuine neural generalization failures**, not evaluator bugs.


## 2. Failure Breakdown Across Suites (`A..F` Taxonomy)

| Suite | `A_REL_INTERP` | `B_VAR_BIND` | `C_COMPOSITION` | `D_PLANNING` | `E_EXECUTION` | `F_EVAL_SCHEMA` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `F_Unseen_Composition` | 0 | 4 | 0 | 11 | 0 | 0 |
| `G_Difficulty_4Step` | 0 | 0 | 0 | 15 | 0 | 0 |
| `BlindOOD160` | 15 | 3 | 0 | 62 | 0 | 0 |
| `A_Numerical_Gen` | 8 | 0 | 0 | 0 | 0 | 0 |
| `C_Lexical_Paraphrase` | 12 | 0 | 0 | 0 | 0 | 0 |
| `E_Direction_Reversal` | 6 | 0 | 0 | 0 | 0 | 0 |

## 3. Structural Causes Identified in `CandF_AdaptiveMathWM`

1. **Step-Horizon Softmax & Premature Stopping (`D_PLANNING_FAILURE`):** `n_steps_head` is a global 4-way classifier over `h_glob` trained with `0` depth-4 examples (`MathGround680 Train240` has max depth 3), so `CandF` predicts `n_steps = 1` on `F_Unseen_Composition` (`Transfer ... then add`) and `n_steps <= 3` on `G_Difficulty_4Step` (`4` operations).
2. **Global-Only Recurrent Decoder (`C_COMPOSITION_FAILURE`):** In `CandF`, `dag_gru` receives only `[h_glob, prev_step_vec]` without re-attending to text tokens `seq_hidden` or unconsumed quantity nodes `q_rel` conditioned on the current subgoal/step, causing it to lose or repeat operations on unfamiliar compositions.
3. **Broadcast Working-Memory Update (`B_QUANTITY_VAR_BINDING`):** `wm_step_gru` broadcasts the exact same `[res_vec, op_v]` to all 6 `wm_slots`, erasing entity-specific state identity when one entity is updated (`A - m`) and then queried or modified again (`+ extra`).
4. **Signed Polarity & Lexical Sensitivity (`A_REL_INTERPRETATION`):** `E_Direction_Reversal` (`0.6667` neural) shows residual `SUB` polarity flips on reversed syntax, and `C_Lexical_Paraphrase` (`0.3333`) + `A_Numerical_Gen` (`0.5556`) show lexical/scale sensitivity when `q_surf` + global mean pooling dominate.

## 4. Representative Sample Failures (Verbatim Traces)

- **`F_Unseen_Composition` `F_0`** (`D_PLANNING_FAILURE`, stage `premature_stop_pred_1_vs_gold_2`):
  - Q: `Depot Alpha stores 188 servo motors and Depot Beta stores 87. Transfer 22 from Depot Alpha to Depot Beta, then add 27 to the former. Final count in the former?`
  - `n_steps_probs`: `[0.6293, 0.3503, 0.0177, 0.0027]` | `has_next_probs`: `[0.4269, 0.0004, 0.0053, 0.0]`
  - Gold: `[('SUB', ['@q0', '@q2']), ('ADD', ['@res_1', '@q3'])]` vs Pred: `[('SUB', ['@q0', '@q3'])]`
- **`F_Unseen_Composition` `F_1`** (`D_PLANNING_FAILURE`, stage `premature_stop_pred_1_vs_gold_2`):
  - Q: `甲仓存有211件伺服电机，乙仓存有95件。从甲仓调拨50件到乙仓，随后向后者补货26件。后者最终有多少？`
  - `n_steps_probs`: `[0.9821, 0.0164, 0.0012, 0.0002]` | `has_next_probs`: `[0.0208, 0.0004, 0.0, 0.0001]`
  - Gold: `[('ADD', ['@q1', '@q2']), ('ADD', ['@res_1', '@q3'])]` vs Pred: `[('ADD', ['@q1', '@q3'])]`
- **`G_Difficulty_4Step` `G_0`** (`D_PLANNING_FAILURE`, stage `premature_stop_pred_3_vs_gold_4`):
  - Q: `Combine 94 and 55 lithium packs into a shared pool, subtract 16 for QA, multiply the remaining pool by 4, and add 31 reserve. Final total?`
  - `n_steps_probs`: `[0.0031, 0.191, 0.8022, 0.0038]` | `has_next_probs`: `[0.9999, 0.9347, 0.0001, 0.0008]`
  - Gold: `[('ADD', ['@q0', '@q1']), ('SUB', ['@res_1', '@q2']), ('MUL', ['@res_2', '@q3']), ('ADD', ['@res_3', '@q4'])]` vs Pred: `[('ADD', ['@q0', '@q1']), ('SUB', ['@res_1', '@q2']), ('MUL', ['@res_2', '@q3'])]`
- **`G_Difficulty_4Step` `G_1`** (`D_PLANNING_FAILURE`, stage `premature_stop_pred_3_vs_gold_4`):
  - Q: `合并72件与89件锂电池组为共享池，先抽检14件，剩余乘以3倍，再加11件备用。最终总数？`
  - `n_steps_probs`: `[0.1853, 0.1505, 0.6608, 0.0035]` | `has_next_probs`: `[0.999, 0.7221, 0.0001, 0.0001]`
  - Gold: `[('ADD', ['@q0', '@q1']), ('SUB', ['@res_1', '@q2']), ('MUL', ['@res_2', '@q3']), ('ADD', ['@res_3', '@q4'])]` vs Pred: `[('ADD', ['@q0', '@q1']), ('SUB', ['@res_1', '@q4']), ('MUL', ['@res_1', '@q3'])]`
- **`BlindOOD160/entity_transfer_conservation` `mg_blind_ood_0001`** (`D_PLANNING_FAILURE`, stage `premature_stop_pred_1_vs_gold_2`):
  - Q: `Vault Helios stores 152 quartz wafers and Vault Orion stores 179. Transfer 83 from Vault Helios to Vault Orion, then add 15 to the former. Final count in the former?`
  - `n_steps_probs`: `[0.8128, 0.1748, 0.0022, 0.0102]` | `has_next_probs`: `[0.0616, 0.0003, 0.0076, 0.0]`
  - Gold: `[('SUB', ['@q0', '@q2']), ('ADD', ['@res_1', '@q3'])]` vs Pred: `[('SUB', ['@q0', '@q3'])]`
- **`BlindOOD160/predicate_polarity_direction` `mg_blind_ood_0002`** (`A_REL_INTERPRETATION`, stage `step_1_op_mismatch:RATIO_PART!=SUB`):
  - Q: `Engineers drew 39 valve gaskets out of Vault Helios carrying 93. Remaining count?`
  - `n_steps_probs`: `[1.0, 0.0, 0.0, 0.0]` | `has_next_probs`: `[0.0001, 0.0, 0.0021, 0.0]`
  - Gold: `[('SUB', ['@q0', '@q1'])]` vs Pred: `[('RATIO_PART', ['@q0', '@q1', '@q1'])]`
- **`BlindOOD160/rate_time_accumulation` `mg_blind_ood_0003`** (`A_REL_INTERPRETATION`, stage `step_1_op_mismatch:MUL!=ADD`):
  - Q: `Dock Cetus processes 10 quartz wafers per hour for 8 hours, then runs 6 more hours at the same rate. Total produced?`
  - `n_steps_probs`: `[0.0003, 0.9969, 0.0022, 0.0006]` | `has_next_probs`: `[0.9998, 0.0048, 0.0, 0.0001]`
  - Gold: `[('ADD', ['@q1', '@q2']), ('MUL', ['@q0', '@res_1'])]` vs Pred: `[('MUL', ['@q0', '@q1']), ('SUB', ['@res_1', '@q2'])]`
