# NLA M15.16.2.9 — Mathematical Failure Taxonomy (`M15_13_Full_ABCDEF` across 184 Problems)

- **Audited:** `184` problems (`m15_13_dev=22`, `m15_13_diagnostic=22`, `m15_16_2_dev=60`, `m15_8_dev_80q=80`)

- **Exact Solved:** `55 / 184` (`0.2989`) | **Failures:** `129`

- **Verification / WM Effect (`Plus_ABCDE -> Full_ABCDEF`):** `repairs=0`, `regressions=0`


## 1. Earliest-Stage Error Category Distribution (A–G)

| Category | Count | % of Failures | `m15_13_dev(22)` | `m15_13_diag(22)` | `m15_16_2_dev(60)` | `m15_8_dev(80)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXACT_SOLVED` | 55 | — | 11 | 16 | 13 | 15 |
| `A_QUANTITY_EXTRACTION` | 57 | 44.2% | 1 | 1 | 21 | 34 |
| `B_ENTITY_QUANTITY_BINDING` | 13 | 10.1% | 2 | 2 | 0 | 9 |
| `C_PREDICATE_INTERPRETATION` | 13 | 10.1% | 1 | 1 | 6 | 5 |
| `D_MATHEMATICAL_RELATIONSHIP` | 6 | 4.7% | 1 | 0 | 4 | 1 |
| `E_EQUATION_CONSTRUCTION` | 4 | 3.1% | 0 | 0 | 2 | 2 |
| `F_PROBLEM_DECOMPOSITION` | 36 | 27.9% | 6 | 2 | 14 | 14 |
| `G_EXECUTION_AND_VERIFICATION` | 0 | 0.0% | 0 | 0 | 0 | 0 |

## 2. Top Failure Subcategories

- `A_QUANTITY_EXTRACTION::role_leak`: `57`
- `F_PROBLEM_DECOMPOSITION::missing_subgoal`: `32`
- `B_ENTITY_QUANTITY_BINDING::wrong_entity_binding`: `10`
- `C_PREDICATE_INTERPRETATION::predicate_to_op_mismatch`: `9`
- `D_MATHEMATICAL_RELATIONSHIP::op_polarity_or_family_swap`: `6`
- `F_PROBLEM_DECOMPOSITION::extra_or_split_subgoal`: `4`
- `C_PREDICATE_INTERPRETATION::missed_clarify_or_contradiction`: `4`
- `B_ENTITY_QUANTITY_BINDING::multi_entity_under_detection`: `3`
- `E_EQUATION_CONSTRUCTION::wrong_operand_or_dep_order`: `2`
- `E_EQUATION_CONSTRUCTION::equation_value_or_slot_mismatch`: `2`

## 3. Representative Concrete Error Cases

### `C_PREDICATE_INTERPRETATION` (`m15_13_dev_22:m13_dev_002`, lang=`zh`)
- **Problem:** 某班数学及格率去年为 74%，今年上升了 8 个百分点。今年的及格率是多少个百分点？
- **Earliest Failure:** `stage_C_predicate_interpretation` -> `predicate_to_op_mismatch(g1:PCT_PT_SUB!=gold:PCT_PT_ADD)`
- **M15.16.2.8 Probe:** `{'pred': '升', 'action': 'TRANSFER', 'sense': 'transfer_goods', 'schema': 'TRANSFER_3ARG'}`
- **Gold Expected:** `[{'status': 'resolved', 'value': 82.0}]` | **Pred Outputs:** `[{'goal_id': 'g1', 'status': 'resolved', 'value': 66.0}]`

### `F_PROBLEM_DECOMPOSITION` (`m15_13_dev_22:m13_dev_005`, lang=`en`)
- **Problem:** Dana collected 17 stamps. Eva collected 4 fewer stamps than Dana, and Fiona collected 3 times as many stamps as Eva. How many stamps did Fiona collect?
- **Earliest Failure:** `stage_F_problem_decomposition` -> `missing_subgoal(pred=1,gold=2)`
- **M15.16.2.8 Probe:** `{'pred': '17 stamps. Eva collected', 'action': 'SEND', 'sense': 'send_physical', 'schema': 'TRANSFER_3ARG'}`
- **Gold Expected:** `[{'status': 'resolved', 'value': 39.0}]` | **Pred Outputs:** `[{'goal_id': 'g1', 'status': 'resolved', 'value': 68.0}]`

### `B_ENTITY_QUANTITY_BINDING` (`m15_13_dev_22:m13_dev_006`, lang=`mixed`)
- **Problem:** Server 1 processes 72 jobs and Server 2 processes 54 jobs. Move 12 jobs from Server 1 to Server 2. How many jobs does Server 2 have now?
- **Earliest Failure:** `stage_B_entity_binding` -> `wrong_entity_binding(1:server 1!=gold:s1)`
- **M15.16.2.8 Probe:** `{'pred': 'Server 2 processes', 'action': 'CHARGE_POWER', 'sense': 'charge_power_vs_fee', 'schema': 'BINARY_ACTOR_TARGET'}`
- **Gold Expected:** `[{'status': 'resolved', 'value': 66.0}]` | **Pred Outputs:** `[{'goal_id': 'g1', 'status': 'resolved', 'value': 84.0}]`

### `D_MATHEMATICAL_RELATIONSHIP` (`m15_13_dev_22:m13_dev_009`, lang=`en`)
- **Problem:** Monthly traffic is 400 visits and grows by 25%. What is the new monthly traffic?
- **Earliest Failure:** `stage_D_math_relationship` -> `op_polarity_or_family_swap(g1:PCT_SUB!=gold:PCT_ADD)`
- **M15.16.2.8 Probe:** `{'pred': 'visits', 'action': 'INFORM', 'sense': 'inform_status', 'schema': 'COMM_3ARG'}`
- **Gold Expected:** `[{'status': 'resolved', 'value': 500.0}]` | **Pred Outputs:** `[{'goal_id': 'g1', 'status': 'resolved', 'value': 300.0}]`

### `A_QUANTITY_EXTRACTION` (`m15_13_dev_22:m13_dev_022`, lang=`zh`)
- **Problem:** 某传感器连续记录到 5 个读数：19、7、25、11、14。请返回这组数据的中位数。
- **Earliest Failure:** `stage_A_quantity_extraction` -> `role_leak(5:OPERAND!=gold:DISTRACTOR)`
- **M15.16.2.8 Probe:** `{'pred': '连续记录', 'action': 'DELIVER', 'sense': 'deliver_package', 'schema': 'TRANSFER_3ARG'}`
- **Gold Expected:** `[{'status': 'resolved', 'value': 14.0}]` | **Pred Outputs:** `[{'goal_id': 'g1', 'status': 'resolved', 'value': 12.5}]`

### `E_EQUATION_CONSTRUCTION` (`m15_16_2_dev_60q:m162_dev_op_005`, lang=`mixed`)
- **Problem:** Bunker sensors read 42, 42, 87 块菌包. Average?
- **Earliest Failure:** `stage_E_equation_construction` -> `wrong_operand_or_dep_order(g1:['@num_0', '@num_1']!=gold:['@num_0', '@num_1', '@num_2'])`
- **M15.16.2.8 Probe:** `{'pred': 'sensors read', 'action': 'SEND', 'sense': 'send_physical', 'schema': 'TRANSFER_3ARG'}`
- **Gold Expected:** `[{'goal_id': 'g1', 'status': 'resolved', 'value': 57.0}]` | **Pred Outputs:** `[{'goal_id': 'g1', 'status': 'resolved', 'value': 42.0}]`
