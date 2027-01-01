# NLA M15.16.2.11 — Deep Root-Cause & Evaluator Diagnosis Report

- **Model Audited:** `CandE_s44` (`CandE_AdaptiveDAG_VarBind`, frozen M15.16.2.10) — **NO model changes made prior to this diagnosis.**
- **Evaluator Audit:** `0` gold execution failures across `140` `CM_Dev60 + CM_Blind80` items; `0` serialization-only false negatives.
- **Critical Depth 4/5 Diagnosis (`G_Difficulty_4Step` + `G5_Depth5_Chains`):** `20/27` achieved the **exact target step count (`4` or `5`)**, proving the `0.0000` EM is **NOT** a serialization/evaluator bug or premature-stop failure — it is genuine step-level operator & `reuse_gate` prediction error on unseen English phrasing (`"adds 49"`, `"and removes 15"`, `"shared pool"`).
- **Why Blind OOD80 Depth=2 Scored `0.0357` (`1/28`):** Stage breakdown = `{'3_PLANNING_DEPTH_MISMATCH(pred=1_vs_gold=2)': 6, '2_QUANTITY_ROLE_MISCLASSIFICATION': 13, '2_NUMERIC_TYPING_TIMESTAMP_AS_OPERAND': 7, '4_STEP_1_OP_MISMATCH(pred=ADD_vs_gold=SUB)': 1}` (`step 1` & `step 2` operator/pointer swaps under unseen 2-op pairs `ADD>MUL`, `PCT_SUB>MUL`, `RATIO_PART>ADD`, `SUB>ADD`!).

## 1. Breakdown Across All 8 Failure Groups

| Group | `n` | Passed | Failed | EM | Top Earliest Incorrect Stages |
| --- | ---: | ---: | ---: | ---: | --- |
| `1_Unseen_Compositions_Blind80` | 80 | 7 | 73 | **0.0875** | 3_PLANNING_DEPTH_MISMATCH(pred=1_vs_gold=2):6, 2_QUANTITY_ROLE_MISCLASSIFICATION:18, 2_NUMERIC_TYPING_TIMESTAMP_AS_OPERAND:27 |
| `2_FourStep_CMDev` | 8 | 4 | 4 | **0.5000** | 4_STEP_1_OP_MISMATCH(pred=COND_BRANCH_vs_gold=SUB):4 |
| `2_FourStep_G` | 15 | 0 | 15 | **0.0000** | 4_STEP_SEMANTIC_MISMATCH:15 |
| `3_FiveStep_CMDev` | 4 | 2 | 2 | **0.5000** | 4_STEP_1_OP_MISMATCH(pred=SUB_vs_gold=ADD):1, 2_QUANTITY_ROLE_MISCLASSIFICATION:1 |
| `3_FiveStep_G5` | 12 | 0 | 12 | **0.0000** | 4_STEP_SEMANTIC_MISMATCH:12 |
| `4_Counterfactual_FormerLatter` | 24 | 12 | 12 | **0.5000** | 4_STEP_SEMANTIC_MISMATCH:12 |
| `5_Entity_Gen` | 18 | 11 | 7 | **0.6111** | 4_STEP_SEMANTIC_MISMATCH:7 |
| `6_Timestamp_LongContext` | 20 | 11 | 9 | **0.5500** | 2_NUMERIC_TYPING_TIMESTAMP_AS_OPERAND:9 |
| `7_Backward_And_Direction` | 33 | 14 | 19 | **0.4242** | 4_STEP_SEMANTIC_MISMATCH:19 |
| `8_CrossDomain_48` | 48 | 5 | 43 | **0.1042** | 4_STEP_SEMANTIC_MISMATCH:43 |

## 2. Verbatim Failure Traces (Earliest Incorrect Stage)

### `1_Unseen_Compositions_Blind80`
- **`cm_blind_ood_0000`** (`3_PLANNING_DEPTH_MISMATCH(pred=1_vs_gold=2)`):
  - Q: `Dock Cetus holds 408 quartz wafers and Dock Lyra holds 232. Transfer 71 from Dock Cetus to Dock Lyra, then restock 32 into Dock Cetus. Final in Dock Cetus?`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 408.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 232.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e1'}, {'qid': '@q2', 'val': 71.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q3', 'val': 32.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'NONE'}]`
  - `gold_steps`: `[('SUB', ['@q0', '@q2'], 'forward', False), ('ADD', ['@res_1', '@q3'], 'forward', True)]` | `pred_steps`: `[('SUB', ['@q0', '@q2'], 'forward', True)]`
  - `expected`: `[{'goal_id': 's2', 'status': 'resolved', 'value': 369.0}]` | `pred`: `[{'goal_id': 's1', 'status': 'resolved', 'value': 337.0}]`
- **`cm_blind_ood_0001`** (`2_QUANTITY_ROLE_MISCLASSIFICATION`):
  - Q: `按3:4分配168件光学棱镜给织女厂与牵牛厂，之后再给织女厂追加23件。织女厂总数？`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 3.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 4.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q2', 'val': 168.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q3', 'val': 23.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `[('RATIO_PART', ['@q0', '@q1', '@q2'], 'forward', False), ('ADD', ['@res_1', '@q3'], 'forward', True)]` | `pred_steps`: `[('RATIO_PART', ['@q0', '@q1', '@q2'], 'forward', True)]`
  - `expected`: `[{'goal_id': 's2', 'status': 'resolved', 'value': 23.069767}]` | `pred`: `[{'goal_id': 's1', 'status': 'resolved', 'value': 0.069767}]`
### `2_FourStep_CMDev`
- **`cm_dev_0012`** (`4_STEP_1_OP_MISMATCH(pred=COND_BRANCH_vs_gold=SUB)`):
  - Q: `At Rack Red, start with 103 ceramic tiles, subtract 14, multiply the remainder by 3, add 78, and remove 12. Final stock?`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 103.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 14.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q2', 'val': 3.0, 'unit': 'count', 'role': 'UNIT_FACTOR', 'ent': 'e0'}, {'qid': '@q3', 'val': 78.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q4', 'val': 12.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `[('SUB', ['@q0', '@q1'], 'forward', False), ('MUL', ['@res_1', '@q2'], 'forward', False), ('ADD', ['@res_2', '@q3'], 'forward', False), ('SUB', ['@res_3', '@q4'], 'forward', True)]` | `pred_steps`: `[('COND_BRANCH', ['@q0', '@q1'], 'forward', False), ('MUL', ['@res_1', '@q2'], 'forward', False), ('ADD', ['@res_2', '@q3'], 'forward', False), ('MUL', ['@res_3', '@q4'], 'forward', True)]`
  - `expected`: `[{'goal_id': 's4', 'status': 'resolved', 'value': 333.0}]` | `pred`: `[{'goal_id': 's4', 'status': 'resolved', 'value': 4644.0}]`
- **`cm_dev_0026`** (`4_STEP_1_OP_MISMATCH(pred=COND_BRANCH_vs_gold=SUB)`):
  - Q: `At Sector Dawn, start with 115 servo motors, subtract 14, multiply the remainder by 2, add 98, and remove 21. Final stock?`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 115.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 14.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q2', 'val': 2.0, 'unit': 'count', 'role': 'UNIT_FACTOR', 'ent': 'e0'}, {'qid': '@q3', 'val': 98.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q4', 'val': 21.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `[('SUB', ['@q0', '@q1'], 'forward', False), ('MUL', ['@res_1', '@q2'], 'forward', False), ('ADD', ['@res_2', '@q3'], 'forward', False), ('SUB', ['@res_3', '@q4'], 'forward', True)]` | `pred_steps`: `[('COND_BRANCH', ['@q0', '@q1'], 'forward', False), ('MUL', ['@res_1', '@q2'], 'forward', False), ('ADD', ['@res_2', '@q3'], 'forward', False), ('SUB', ['@res_3', '@q4'], 'forward', True)]`
  - `expected`: `[{'goal_id': 's4', 'status': 'resolved', 'value': 279.0}]` | `pred`: `[{'goal_id': 's4', 'status': 'resolved', 'value': 307.0}]`
### `2_FourStep_G`
- **`G_0`** (`4_STEP_SEMANTIC_MISMATCH`):
  - Q: `Combine 94 and 55 lithium packs into a shared pool, subtract 16 for QA, multiply the remaining pool by 4, and add 31 reserve. Final total?`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 94.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 55.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q2', 'val': 16.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q3', 'val': 4.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q4', 'val': 31.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('ADD', ['@q0', '@q1'], 'forward', False), ('SUB', ['@res_1', '@q2'], 'forward', False), ('MUL', ['@res_1', '@q3'], 'forward', False), ('MUL', ['@res_3', '@q4'], 'forward', True)]`
  - `expected`: `[{'status': 'resolved', 'value': 563.0}]` | `pred`: `[{'goal_id': 's4', 'status': 'resolved', 'value': 18476.0}]`
- **`G_1`** (`4_STEP_SEMANTIC_MISMATCH`):
  - Q: `合并72件与89件锂电池组为共享池，先抽检14件，剩余乘以3倍，再加11件备用。最终总数？`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 72.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 89.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q2', 'val': 14.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q3', 'val': 3.0, 'unit': 'count', 'role': 'UNIT_FACTOR', 'ent': 'e0'}, {'qid': '@q4', 'val': 11.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('ADD', ['@q0', '@q1'], 'forward', False), ('MUL', ['@res_1', '@q2'], 'forward', False), ('MUL', ['@res_2', '@q3'], 'forward', False), ('SUB', ['@res_3', '@q4'], 'forward', True)]`
  - `expected`: `[{'status': 'resolved', 'value': 452.0}]` | `pred`: `[{'goal_id': 's4', 'status': 'resolved', 'value': 6751.0}]`
### `3_FiveStep_CMDev`
- **`cm_dev_0041`** (`4_STEP_1_OP_MISMATCH(pred=SUB_vs_gold=ADD)`):
  - Q: `晨光区原有151件陶瓷砖，加入94件，减去17件，乘以2，加上27件，再扣减6件。最终几件？`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 151.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 94.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q2', 'val': 17.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q3', 'val': 2.0, 'unit': 'count', 'role': 'UNIT_FACTOR', 'ent': 'e0'}, {'qid': '@q4', 'val': 27.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q5', 'val': 6.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `[('ADD', ['@q0', '@q1'], 'forward', False), ('SUB', ['@res_1', '@q2'], 'forward', False), ('MUL', ['@res_2', '@q3'], 'forward', False), ('ADD', ['@res_3', '@q4'], 'forward', False), ('SUB', ['@res_4', '@q5'], 'forward', True)]` | `pred_steps`: `[('SUB', ['@q0', '@q1'], 'forward', False), ('SUB', ['@res_1', '@q2'], 'forward', False), ('MUL', ['@res_2', '@q3'], 'forward', False), ('ADD', ['@res_3', '@q4'], 'forward', False), ('SUB', ['@res_4', '@q5'], 'forward', True)]`
  - `expected`: `[{'goal_id': 's5', 'status': 'resolved', 'value': 477.0}]` | `pred`: `[{'goal_id': 's5', 'status': 'resolved', 'value': 101.0}]`
- **`cm_dev_0055`** (`2_QUANTITY_ROLE_MISCLASSIFICATION`):
  - Q: `红区货架原有136件伺服电机，加入88件，减去8件，乘以2，加上22件，再扣减15件。最终几件？`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 136.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 88.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q2', 'val': 8.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q3', 'val': 2.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q4', 'val': 22.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q5', 'val': 15.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `[('ADD', ['@q0', '@q1'], 'forward', False), ('SUB', ['@res_1', '@q2'], 'forward', False), ('MUL', ['@res_2', '@q3'], 'forward', False), ('ADD', ['@res_3', '@q4'], 'forward', False), ('SUB', ['@res_4', '@q5'], 'forward', True)]` | `pred_steps`: `[('ADD', ['@q0', '@q1'], 'forward', False), ('SUB', ['@res_1', '@q2'], 'forward', False), ('MUL', ['@res_2', '@q3'], 'forward', False), ('ADD', ['@res_3', '@q4'], 'forward', False), ('ADD', ['@res_4', '@q5'], 'forward', True)]`
  - `expected`: `[{'goal_id': 's5', 'status': 'resolved', 'value': 439.0}]` | `pred`: `[{'goal_id': 's5', 'status': 'resolved', 'value': 469.0}]`
### `3_FiveStep_G5`
- **`G5_0`** (`4_STEP_SEMANTIC_MISMATCH`):
  - Q: `Rack Red starts with 63 sensor nodes, adds 49, subtracts 12, multiplies by 2, adds 35, and removes 15. Final count?`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 63.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 49.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q2', 'val': 12.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q3', 'val': 2.0, 'unit': 'count', 'role': 'UNIT_FACTOR', 'ent': 'e0'}, {'qid': '@q4', 'val': 35.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q5', 'val': 15.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('SUB', ['@q0', '@q1'], 'forward', False), ('SUB', ['@res_1', '@q2'], 'forward', False), ('MUL', ['@res_2', '@q3'], 'forward', False), ('ADD', ['@res_3', '@q4'], 'forward', False), ('MUL', ['@res_4', '@q5'], 'forward', True)]`
  - `expected`: `[{'status': 'resolved', 'value': 220.0}]` | `pred`: `[{'goal_id': 's5', 'status': 'resolved', 'value': 585.0}]`
- **`G5_1`** (`4_STEP_SEMANTIC_MISMATCH`):
  - Q: `红区货架原有101件传感节点，加上60件，减去15件，乘以3，加上20件，再减16件。最终几件？`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 101.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 60.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q2', 'val': 15.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q3', 'val': 3.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q4', 'val': 20.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q5', 'val': 16.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('SUB', ['@q0', '@q1'], 'forward', False), ('SUB', ['@res_1', '@q2'], 'forward', False), ('MUL', ['@res_2', '@q3'], 'forward', False), ('ADD', ['@res_3', '@q4'], 'forward', False), ('ADD', ['@res_4', '@q5'], 'forward', True), ('COND_BRANCH', ['@res_5'], 'forward', True)]`
  - `expected`: `[{'status': 'resolved', 'value': 442.0}]` | `pred`: `[]`
### `4_Counterfactual_FormerLatter`
- **`H_0_b`** (`4_STEP_SEMANTIC_MISMATCH`):
  - Q: `Depot Alpha holds 142 filter cartridges and Depot Beta holds 150. Move 21 from Depot Alpha to Depot Beta. How many in the latter?`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 142.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 150.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e1'}, {'qid': '@q2', 'val': 21.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('SUB', ['@q1', '@q2'], 'forward', True)]`
  - `expected`: `[{'status': 'resolved', 'value': 171.0}]` | `pred`: `[{'goal_id': 's1', 'status': 'resolved', 'value': 129.0}]`
- **`H_1_b`** (`4_STEP_SEMANTIC_MISMATCH`):
  - Q: `Depot Alpha holds 203 filter cartridges and Depot Beta holds 145. Move 46 from Depot Alpha to Depot Beta. How many in the latter?`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 203.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 145.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e1'}, {'qid': '@q2', 'val': 46.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('SUB', ['@q1', '@q2'], 'forward', True)]`
  - `expected`: `[{'status': 'resolved', 'value': 191.0}]` | `pred`: `[{'goal_id': 's1', 'status': 'resolved', 'value': 99.0}]`
### `5_Entity_Gen`
- **`B_1`** (`4_STEP_SEMANTIC_MISMATCH`):
  - Q: `极光实验室有303件石墨烯片，北境实验室有142件。从极光实验室转移45件到北境实验室。后者还剩多少？`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 303.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 142.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e1'}, {'qid': '@q2', 'val': 45.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('SUB', ['@q1', '@q2'], 'forward', True)]`
  - `expected`: `[{'status': 'resolved', 'value': 187.0}]` | `pred`: `[{'goal_id': 's1', 'status': 'resolved', 'value': 97.0}]`
- **`B_4`** (`4_STEP_SEMANTIC_MISMATCH`):
  - Q: `极光实验室有282件石墨烯片，北境实验室有183件。从极光实验室转移21件到北境实验室。后者还剩多少？`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 282.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 183.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e1'}, {'qid': '@q2', 'val': 21.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('SUB', ['@q0', '@q2'], 'forward', True)]`
  - `expected`: `[{'status': 'resolved', 'value': 204.0}]` | `pred`: `[{'goal_id': 's1', 'status': 'resolved', 'value': 261.0}]`
### `6_Timestamp_LongContext`
- **`I_LongContext_4K_0`** (`2_NUMERIC_TYPING_TIMESTAMP_AS_OPERAND`):
  - Q: `传感器节点9042在凌晨3时记录备用冷却液流速18升，当前仅作历史审计存档，不参与本次库存核算。 Archived manifest #7302 logged 615 legacy relay modules prior to quarterly recalibration in sector four. Archived manifest #7302 logged 615 legacy relay modules prior to quarterly recalibration in sector four. R`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 8.0, 'unit': 'time_hr', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 211.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q2', 'val': 65.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('SUB', ['@q1', '@q0'], 'forward', False), ('ADD', ['@res_1', '@q2'], 'forward', True)]`
  - `expected`: `[{'status': 'resolved', 'value': 146.0}]` | `pred`: `[{'goal_id': 's2', 'status': 'resolved', 'value': 268.0}]`
- **`I_LongContext_4K_2`** (`2_NUMERIC_TYPING_TIMESTAMP_AS_OPERAND`):
  - Q: `Archived manifest #7302 logged 615 legacy relay modules prior to quarterly recalibration in sector four. 传感器节点9042在凌晨3时记录备用冷却液流速18升，当前仅作历史审计存档，不参与本次库存核算。 Archived manifest #7302 logged 615 legacy relay modules prior to quarterly recalibration in sector four. R`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 8.0, 'unit': 'time_hr', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 259.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q2', 'val': 46.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('SUB', ['@q1', '@q0'], 'forward', False), ('ADD', ['@res_1', '@q2'], 'forward', True)]`
  - `expected`: `[{'status': 'resolved', 'value': 213.0}]` | `pred`: `[{'goal_id': 's2', 'status': 'resolved', 'value': 297.0}]`
### `7_Backward_And_Direction`
- **`E_1`** (`4_STEP_SEMANTIC_MISMATCH`):
  - Q: `已从甲仓提取44件玻璃试剂瓶，甲仓原存125件。剩余多少？`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 44.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 125.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('SUB', ['@q0', '@q1'], 'forward', True)]`
  - `expected`: `[{'status': 'resolved', 'value': 81.0}]` | `pred`: `[{'goal_id': 's1', 'status': 'resolved', 'value': -81.0}]`
- **`E_4`** (`4_STEP_SEMANTIC_MISMATCH`):
  - Q: `已从甲仓提取48件玻璃试剂瓶，甲仓原存149件。剩余多少？`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 48.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 149.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('SUB', ['@q0', '@q1'], 'forward', True)]`
  - `expected`: `[{'status': 'resolved', 'value': 101.0}]` | `pred`: `[{'goal_id': 's1', 'status': 'resolved', 'value': -101.0}]`
### `8_CrossDomain_48`
- **`xd_cap_00`** (`4_STEP_SEMANTIC_MISMATCH`):
  - Q: `Cluster Node has 83 GB memory limit; Job A requests 39 GB and Job B requests 66 GB. If combined demand exceeds 83, flag capacity overflow; otherwise compute remaining headroom.`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 83.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 39.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e1'}, {'qid': '@q2', 'val': 66.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e1'}, {'qid': '@q3', 'val': 83.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('SUB', ['@q0', '@q1'], 'forward', False), ('ADD', ['@res_1', '@q2'], 'forward', False), ('SUB', ['@res_2', '@q3'], 'forward', True)]`
  - `expected`: `[{'status': 'clarify', 'reason': 'CONTRADICTION', 'value': None}]` | `pred`: `[{'goal_id': 's3', 'status': 'resolved', 'value': 27.0}]`
- **`xd_cap_01`** (`4_STEP_SEMANTIC_MISMATCH`):
  - Q: `计算节点上限为78GB内存，任务A申请48GB，任务B申请33GB。若总需求大于78GB则报超限，否则返回剩余可用内存。`
  - `pred_quantities`: `[{'qid': '@q0', 'val': 78.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q1', 'val': 48.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q2', 'val': 33.0, 'unit': 'count', 'role': 'OPERAND', 'ent': 'e0'}, {'qid': '@q3', 'val': 78.0, 'unit': 'count', 'role': 'TARGET_THRESHOLD', 'ent': 'e0'}]`
  - `gold_steps`: `None` | `pred_steps`: `[('ADD', ['@q0', '@q1'], 'forward', True), ('SUB', ['@res_1', '@q2'], 'forward', True)]`
  - `expected`: `[{'status': 'clarify', 'reason': 'CONTRADICTION', 'value': None}]` | `pred`: `[{'goal_id': 's1', 'status': 'resolved', 'value': 126.0}, {'goal_id': 's2', 'status': 'resolved', 'value': 93.0}]`
