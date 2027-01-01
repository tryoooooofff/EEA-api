# M15.3 White-Box Trace Inspection Report

- **Trace file**: `/home/user/EEA/eaa-agent-platform-infrastructure/reports/m23-uir/m15_3/traces/M15_3_C4-seed43__m15_3_200q.jsonl` (`N = 200`)

## Bucket Counts (up to 25 inspected samples per bucket)

| Bucket | Count |
|---|---:|
| `1_loc_step_success` | 72 |
| `2_loc_step_failure` | 86 |
| `3_minimal_repair_success` | 14 |
| `4_minimal_repair_failure` | 118 |
| `5_exec_recovery_success` | 22 |
| `6_exec_recovery_failure` | 19 |
| `7_retain_valid_kept` | 68 |
| `8_false_reversal_or_rollback` | 3 |

## Top Failure Modes

| Cause | Count |
|---|---:|
| `repair_wrong_final_ans` | 118 |
| `loc_miss_c1_p4` | 15 |
| `loc_miss_c2_p0` | 14 |
| `loc_miss_c1_p3` | 11 |
| `loc_miss_c1_p2` | 11 |
| `loc_miss_c1_p0` | 9 |
| `loc_miss_c3_p4` | 9 |
| `exec_fail_DIVIDE_BY_ZERO_ERROR` | 5 |
| `exec_fail_CONSTRAINT_OR_SCHEMA_MISMATCH` | 5 |
| `exec_fail_TOOL_TIMEOUT_OR_EMPTY` | 5 |
| `loc_miss_c2_p4` | 5 |
| `loc_miss_c3_p0` | 3 |
| `loc_miss_c3_p2` | 3 |
| `exec_fail_MULTI_TURN_STALE_VALUE` | 3 |
| `false_reversal_r2w` | 3 |

## `1_loc_step_success` (showing 5 of 72)

- **m15_3_u200_008** (`loc_earliest_step`): `init_ok=False -> final_ok=False`, `step causal=1 pred=1`, `type causal=WRONG_OPERATOR pred=COUNT_SIGN_VIOLATION`, `action=RETAIN` (`ready`)
  - Q: `Owen logged 18 parcels, Liam logged 29, Priya logged 31, and 18 were held. Remaining?`
  - Init: `step subtract <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3>` | Final: `step subtract <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3>` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3>`
- **m15_3_u200_011** (`loc_earliest_step`): `init_ok=False -> final_ok=False`, `step causal=1 pred=1`, `type causal=WRONG_OPERATOR pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the orchard, start with 27 baskets, deduct 39 bruised, scale by 36, and add 33 reserve. Total?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; multiply <res_1> <num_3>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; multiply <res_1> <num_3>` | Gold: `step subtract <num_0> <num_1> ; multiply <res_0> <num_2> ; add <res_1> <num_3>`
- **m15_3_u200_016** (`loc_earliest_step`): `init_ok=False -> final_ok=False`, `step causal=1 pred=1`, `type causal=WRONG_OPERATOR pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`review_cot_recovered`)
  - Q: `At the airfield, start with 16 parcels, deduct 18 held, scale by 16, and add 37 reserve. Total?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; multiply <res_1> <num_3>` | Gold: `step subtract <num_0> <num_1> ; multiply <res_0> <num_2> ; add <res_1> <num_3>`
- **m15_3_u200_021** (`loc_earliest_step`): `init_ok=False -> final_ok=False`, `step causal=1 pred=1`, `type causal=WRONG_OPERATOR pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the marina, start with 20 vessels, deduct 38 delayed, scale by 20, and add 15 reserve. Total?`
  - Init: `step add <num_0> <num_1> ; subtract <res_0> <num_2> ; add <res_1> <num_3>` | Final: `step add <num_0> <num_1> ; subtract <res_0> <num_2> ; add <res_1> <num_3>` | Gold: `step subtract <num_0> <num_1> ; multiply <res_0> <num_2> ; add <res_1> <num_3>`
- **m15_3_u200_036** (`error_type_diag`): `init_ok=False -> final_ok=False`, `step causal=1 pred=1`, `type causal=NEGATION_CONTRAST_ERROR pred=NEGATION_CONTRAST_ERROR`, `action=REVISE_PLAN` (`review_cot_recovered`)
  - Q: `In the observatory, 37 prime captures (ignore 16 labeled archive) plus 3 incoming captures are scored at 11 each. Score?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; divide <res_1> <res_1>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; multiply <res_1> <num_3>` | Gold: `step add <num_0> <num_2> ; multiply <res_0> <num_3>`

## `2_loc_step_failure` (showing 5 of 86)

- **m15_3_u200_001** (`loc_earliest_step`): `init_ok=False -> final_ok=False`, `step causal=1 pred=3`, `type causal=WRONG_OPERATOR pred=WRONG_OPERAND_SLOT`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the observatory, start with 24 captures, deduct 23 blurred, scale by 41, and add 29 reserve. Total?`
  - Init: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Final: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Gold: `step subtract <num_0> <num_1> ; multiply <res_0> <num_2> ; add <res_1> <num_3>`
- **m15_3_u200_004** (`loc_earliest_step`): `init_ok=False -> final_ok=True`, `step causal=1 pred=4`, `type causal=WRONG_OPERAND_SLOT pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the foundry, combine 17, 39, and 24 ingots, subtract 40 cracked, then multiply by 24 per batch. Total?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>`
- **m15_3_u200_006** (`loc_earliest_step`): `init_ok=False -> final_ok=False`, `step causal=1 pred=0`, `type causal=WRONG_OPERATOR pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the vineyard, start with 14 barrels, deduct 36 spoiled, scale by 15, and add 31 reserve. Total?`
  - Init: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Final: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Gold: `step subtract <num_0> <num_1> ; multiply <res_0> <num_2> ; add <res_1> <num_3>`
- **m15_3_u200_009** (`loc_earliest_step`): `init_ok=False -> final_ok=True`, `step causal=1 pred=4`, `type causal=WRONG_OPERAND_SLOT pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the observatory, combine 35, 13, and 37 captures, subtract 41 blurred, then multiply by 29 per batch. Total?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>`
- **m15_3_u200_013** (`loc_earliest_step`): `init_ok=False -> final_ok=False`, `step causal=2 pred=0`, `type causal=WRONG_OPERATOR pred=COUNT_SIGN_VIOLATION`, `action=RETAIN` (`cot_plan_preserved`)
  - Q: `Tara logged 37 vessels, Rosa logged 42, Owen logged 33, and 24 were delayed. Remaining?`
  - Init: `step add <num_0> <num_1> ; subtract <res_0> <num_2> ; divide <res_1> 3` | Final: `step add <num_0> <num_1> ; subtract <res_0> <num_2> ; divide <res_1> 3` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3>`

## `3_minimal_repair_success` (showing 5 of 14)

- **m15_3_u200_004** (`loc_earliest_step`): `init_ok=False -> final_ok=True`, `step causal=1 pred=4`, `type causal=WRONG_OPERAND_SLOT pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the foundry, combine 17, 39, and 24 ingots, subtract 40 cracked, then multiply by 24 per batch. Total?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>`
- **m15_3_u200_009** (`loc_earliest_step`): `init_ok=False -> final_ok=True`, `step causal=1 pred=4`, `type causal=WRONG_OPERAND_SLOT pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the observatory, combine 35, 13, and 37 captures, subtract 41 blurred, then multiply by 29 per batch. Total?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>`
- **m15_3_u200_014** (`loc_earliest_step`): `init_ok=False -> final_ok=True`, `step causal=1 pred=4`, `type causal=WRONG_OPERAND_SLOT pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the vineyard, combine 17, 41, and 27 barrels, subtract 14 spoiled, then multiply by 33 per batch. Total?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>`
- **m15_3_u200_019** (`loc_earliest_step`): `init_ok=False -> final_ok=True`, `step causal=1 pred=4`, `type causal=WRONG_OPERAND_SLOT pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the orchard, combine 18, 25, and 19 baskets, subtract 29 bruised, then multiply by 16 per batch. Total?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>`
- **m15_3_u200_024** (`loc_earliest_step`): `init_ok=False -> final_ok=True`, `step causal=1 pred=4`, `type causal=WRONG_OPERAND_SLOT pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the airfield, combine 17, 20, and 21 parcels, subtract 33 held, then multiply by 16 per batch. Total?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3> ; multiply <res_2> <num_4>`

## `4_minimal_repair_failure` (showing 5 of 118)

- **m15_3_u200_001** (`loc_earliest_step`): `init_ok=False -> final_ok=False`, `step causal=1 pred=3`, `type causal=WRONG_OPERATOR pred=WRONG_OPERAND_SLOT`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the observatory, start with 24 captures, deduct 23 blurred, scale by 41, and add 29 reserve. Total?`
  - Init: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Final: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Gold: `step subtract <num_0> <num_1> ; multiply <res_0> <num_2> ; add <res_1> <num_3>`
- **m15_3_u200_006** (`loc_earliest_step`): `init_ok=False -> final_ok=False`, `step causal=1 pred=0`, `type causal=WRONG_OPERATOR pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the vineyard, start with 14 barrels, deduct 36 spoiled, scale by 15, and add 31 reserve. Total?`
  - Init: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Final: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Gold: `step subtract <num_0> <num_1> ; multiply <res_0> <num_2> ; add <res_1> <num_3>`
- **m15_3_u200_008** (`loc_earliest_step`): `init_ok=False -> final_ok=False`, `step causal=1 pred=1`, `type causal=WRONG_OPERATOR pred=COUNT_SIGN_VIOLATION`, `action=RETAIN` (`ready`)
  - Q: `Owen logged 18 parcels, Liam logged 29, Priya logged 31, and 18 were held. Remaining?`
  - Init: `step subtract <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3>` | Final: `step subtract <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3>` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3>`
- **m15_3_u200_011** (`loc_earliest_step`): `init_ok=False -> final_ok=False`, `step causal=1 pred=1`, `type causal=WRONG_OPERATOR pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the orchard, start with 27 baskets, deduct 39 bruised, scale by 36, and add 33 reserve. Total?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; multiply <res_1> <num_3>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; multiply <res_1> <num_3>` | Gold: `step subtract <num_0> <num_1> ; multiply <res_0> <num_2> ; add <res_1> <num_3>`
- **m15_3_u200_013** (`loc_earliest_step`): `init_ok=False -> final_ok=False`, `step causal=2 pred=0`, `type causal=WRONG_OPERATOR pred=COUNT_SIGN_VIOLATION`, `action=RETAIN` (`cot_plan_preserved`)
  - Q: `Tara logged 37 vessels, Rosa logged 42, Owen logged 33, and 24 were delayed. Remaining?`
  - Init: `step add <num_0> <num_1> ; subtract <res_0> <num_2> ; divide <res_1> 3` | Final: `step add <num_0> <num_1> ; subtract <res_0> <num_2> ; divide <res_1> 3` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3>`

## `5_exec_recovery_success` (showing 5 of 22)

- **m15_3_u200_097** (`exec_feedback_recovery`): `init_ok=True -> final_ok=True`, `step causal=1 pred=2`, `type causal=OOB_REF_OR_INSUFFICIENT_OPS pred=OOB_REF_OR_INSUFFICIENT_OPS`, `action=RETAIN` (`cot_plan_preserved`)
  - Q: `Sum 67 and 9 containers, then multiply by 6 zones at the harbor. Total?`
  - Init: `step add <num_0> <num_1> ; multiply <res_0> <num_2>` | Final: `step add <num_0> <num_1> ; multiply <res_0> <num_2>` | Gold: `step add <num_0> <num_1> ; multiply <res_0> <num_2>`
- **m15_3_u200_098** (`exec_feedback_recovery`): `init_ok=True -> final_ok=True`, `step causal=1 pred=2`, `type causal=INTERMEDIATE_RES_REF_ERROR pred=INTERMEDIATE_RES_REF_ERROR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `Add 52 and 8 baskets, multiply that total by 6, and deduct 5 bruised. Final?`
  - Init: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Final: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Gold: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>`
- **m15_3_u200_100** (`exec_feedback_recovery`): `init_ok=True -> final_ok=True`, `step causal=1 pred=1`, `type causal=CONSTRAINT_OR_SCHEMA_MISMATCH pred=COUNT_SIGN_VIOLATION`, `action=EXEC_RECOVER` (`pass2_unchanged_plan`)
  - Q: `How many vessels remain at the marina if 78 arrived and 26 were berthed?`
  - Init: `step subtract <num_0> <num_1>` | Final: `step subtract <num_0> <num_1>` | Gold: `step subtract <num_0> <num_1>`
- **m15_3_u200_102** (`exec_feedback_recovery`): `init_ok=True -> final_ok=True`, `step causal=1 pred=3`, `type causal=CONSTRAINT_OR_SCHEMA_MISMATCH pred=CONSTRAINT_OR_SCHEMA_MISMATCH`, `action=RETAIN` (`cot_plan_preserved`)
  - Q: `What is the average number of artifacts across museum shifts A, B, and C with 28, 36, and 37?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; divide <res_1> 3` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; divide <res_1> 3` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; divide <res_1> 3`
- **m15_3_u200_103** (`exec_feedback_recovery`): `init_ok=True -> final_ok=True`, `step causal=1 pred=1`, `type causal=MULTI_TURN_STALE_VALUE pred=MULTI_TURN_STALE_VALUE`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `Tara logged 96 parcels and 4 backup parcels at 4 credits each.`
  - Init: `step add <num_0> <num_1> ; multiply <res_0> <num_2>` | Final: `step add <num_0> <num_1> ; multiply <res_0> <num_2>` | Gold: `step add <num_0> <num_1> ; multiply <res_0> <num_2>`

## `6_exec_recovery_failure` (showing 5 of 19)

- **m15_3_u200_023** (`loc_earliest_step`): `init_ok=False -> final_ok=False`, `step causal=2 pred=3`, `type causal=OOB_REF_OR_INSUFFICIENT_OPS pred=DIVIDE_BY_ZERO_ERROR`, `action=EXEC_RECOVER` (`pass2_unchanged_plan`)
  - Q: `Sam logged 35 artifacts, Quinn logged 15, Owen logged 19, and 13 were restored. Remaining?`
  - Init: `step add <num_0> <num_1> ; subtract <res_0> <num_2> ; divide <res_1> <num_4>` | Final: `step add <num_0> <num_1> ; subtract <res_0> <num_2> ; divide <res_1> <num_4>` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3>`
- **m15_3_u200_096** (`exec_feedback_recovery`): `init_ok=False -> final_ok=False`, `step causal=2 pred=2`, `type causal=DIVIDE_BY_ZERO_ERROR pred=DIVIDE_BY_ZERO_ERROR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the observatory, combine 34 and 7 captures, ignore 0 stalled lines, and divide across 6 active lines. Per line?`
  - Init: `step add <num_0> <num_1> ; divide <res_0> <num_2>` | Final: `step add <num_0> <num_1> ; divide <res_0> <num_2>` | Gold: `step add <num_0> <num_1> ; divide <res_0> <num_3>`
- **m15_3_u200_099** (`exec_feedback_recovery`): `init_ok=False -> final_ok=False`, `step causal=1 pred=1`, `type causal=CONSTRAINT_OR_SCHEMA_MISMATCH pred=PROBABILITY_BOUND_VIOLATION`, `action=RETAIN` (`ready`)
  - Q: `Out of 20 ingots tested at the foundry, 13 passed. What is the probability a random item passed?`
  - Init: `step divide <num_0> <num_1>` | Final: `step divide <num_0> <num_1>` | Gold: `step divide <num_1> <num_0>`
- **m15_3_u200_101** (`exec_feedback_recovery`): `init_ok=False -> final_ok=False`, `step causal=2 pred=2`, `type causal=TOOL_TIMEOUT_OR_EMPTY pred=INTERMEDIATE_RES_REF_ERROR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `Combine 28 and 4 barrels at the vineyard and subtract 5 spoiled. Net?`
  - Init: `step add <num_0> <num_1> ; divide <res_0> <num_2>` | Final: `step add <num_0> <num_1> ; divide <res_0> <num_2>` | Gold: `step add <num_0> <num_1> ; subtract <res_0> <num_2>`
- **m15_3_u200_104** (`exec_feedback_recovery`): `init_ok=False -> final_ok=False`, `step causal=2 pred=2`, `type causal=DIVIDE_BY_ZERO_ERROR pred=DIVIDE_BY_ZERO_ERROR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `At the observatory, combine 71 and 13 captures, ignore 0 stalled lines, and divide across 6 active lines. Per line?`
  - Init: `step add <num_0> <num_1> ; divide <res_0> <num_2>` | Final: `step add <num_0> <num_1> ; divide <res_0> <num_2>` | Gold: `step add <num_0> <num_1> ; divide <res_0> <num_3>`

## `7_retain_valid_kept` (showing 5 of 68)

- **m15_3_u200_002** (`loc_earliest_step`): `init_ok=True -> final_ok=True`, `step causal=0 pred=2`, `type causal=NONE_VALID pred=INTERMEDIATE_RES_REF_ERROR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `Combine 27 and 20 containers at the harbor, multiply that subtotal by 23, then remove 34 quarantined. Final?`
  - Init: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Final: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Gold: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>`
- **m15_3_u200_003** (`loc_earliest_step`): `init_ok=True -> final_ok=True`, `step causal=0 pred=1`, `type causal=NONE_VALID pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `Umar logged 25 baskets, Nora logged 31, Priya logged 22, and 17 were bruised. Remaining?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3>` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; subtract <res_1> <num_3>`
- **m15_3_u200_005** (`loc_earliest_step`): `init_ok=True -> final_ok=True`, `step causal=0 pred=6`, `type causal=NONE_VALID pred=EARLY_STOP_OR_MISSING_STEP`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `Add 39, 42, 41, 27, and 37 vessels from Quinn's marina, then subtract 23 delayed. Net?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; add <res_1> <num_3> ; add <res_2> <num_4> ; subtract <res_3> <num_5>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; add <res_1> <num_3> ; add <res_2> <num_4> ; subtract <res_3> <num_5>` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; add <res_1> <num_3> ; add <res_2> <num_4> ; subtract <res_3> <num_5>`
- **m15_3_u200_007** (`loc_earliest_step`): `init_ok=True -> final_ok=True`, `step causal=0 pred=2`, `type causal=NONE_VALID pred=INTERMEDIATE_RES_REF_ERROR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `Combine 31 and 29 artifacts at the museum, multiply that subtotal by 40, then remove 23 restored. Final?`
  - Init: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Final: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>` | Gold: `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; subtract <res_1> <num_3>`
- **m15_3_u200_010** (`loc_earliest_step`): `init_ok=True -> final_ok=True`, `step causal=0 pred=6`, `type causal=NONE_VALID pred=EARLY_STOP_OR_MISSING_STEP`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `Add 27, 17, 13, 24, and 27 containers from Sam's harbor, then subtract 31 quarantined. Net?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; add <res_1> <num_3> ; add <res_2> <num_4> ; subtract <res_3> <num_5>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; add <res_1> <num_3> ; add <res_2> <num_4> ; subtract <res_3> <num_5>` | Gold: `step add <num_0> <num_1> ; add <res_0> <num_2> ; add <res_1> <num_3> ; add <res_2> <num_4> ; subtract <res_3> <num_5>`

## `8_false_reversal_or_rollback` (showing 3 of 3)

- **m15_3_u200_111** (`exec_feedback_recovery`): `init_ok=True -> final_ok=False`, `step causal=1 pred=1`, `type causal=MULTI_TURN_STALE_VALUE pred=MULTI_TURN_STALE_VALUE`, `action=REVISE_PLAN` (`review_cot_recovered`)
  - Q: `Rosa logged 53 parcels and 14 backup parcels at 5 credits each.`
  - Init: `step add <num_0> <num_1> ; multiply <res_0> <num_2>` | Final: `step add <num_0> <num_1> ; divide <res_0> <num_2>` | Gold: `step add <num_0> <num_1> ; multiply <res_0> <num_2>`
- **m15_3_u200_119** (`exec_feedback_recovery`): `init_ok=True -> final_ok=False`, `step causal=1 pred=1`, `type causal=MULTI_TURN_STALE_VALUE pred=MULTI_TURN_STALE_VALUE`, `action=REVISE_PLAN` (`review_cot_recovered`)
  - Q: `Priya logged 49 parcels and 8 backup parcels at 5 credits each.`
  - Init: `step add <num_0> <num_1> ; multiply <res_0> <num_2>` | Final: `step add <num_0> <num_1> ; divide <res_0> <num_2>` | Gold: `step add <num_0> <num_1> ; multiply <res_0> <num_2>`
- **m15_3_u200_164** (`entities_ge_5`): `init_ok=True -> final_ok=False`, `step causal=0 pred=4`, `type causal=NONE_VALID pred=WRONG_OPERATOR`, `action=REVISE_PLAN` (`pass2_unchanged_plan`)
  - Q: `Totals by station at marina: Vera 8, Nora 13, Quinn 17, Priya 11, Rosa 30, Liam 19, Owen 24, after removing 17 delayed vessels. Net total?`
  - Init: `step add <num_0> <num_1> ; add <res_0> <num_2> ; add <res_1> <num_3> ; multiply <res_2> <num_4>` | Final: `step add <num_0> <num_1> ; add <res_0> <num_2> ; add <res_1> <num_3> ; multiply <res_2> <num_4>` | Gold: `step add <num_0> <num_1> <num_2> <num_3> ; add <res_0> <num_4> <num_5> <num_6> ; subtract <res_1> <num_7>`
