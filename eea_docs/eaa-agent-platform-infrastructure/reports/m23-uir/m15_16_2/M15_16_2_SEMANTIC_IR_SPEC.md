# NLA M15.16.2 Semantic IR Specification

## 1. Compatibility & Schema Contract
`M15.16.2` builds cleanly on the verified `M1513SemanticIR` dataclass (`m15_13_semantic_ir.py`) and adds complete dataset-level provenance & annotation fields (`m15_16_2_gold_schema.json`).

## 2. Typed Semantic IR Fields
- **`intent` (`12` classes)**: `single_goal`, `sequential_chain`, `independent_parallel`, `multi_output_parallel`, `combined_dag`, `conditional_branch`, `multi_entity_chain`, `partial_clarify`, `ambiguous_clarify`, `contradiction_clarify`, `unsupported_clarify`, `overflow_clarify`.
- **`numeric_spans`**: Each entry binds `@num_i` (`raw_text`, `char_start`, `char_end`, `value`, `unit`, `numeric_type` in `15` types, `semantic_role` in `11` roles, `associated_entity`, `is_operand`, `is_constraint`, `is_identifier_or_distractor`, `is_intermediate_ref`).
- **`entities` & `coref_links`**: Canonical entity identities (`entity_id`, `canonical_name`, `aliases`, `entity_role` in `{subject, source, target, other}`, `is_queried`, `evidence_spans`) plus mention-to-antecedent `coref_links`.
- **`goals` (1–6 slots; >6 triggers `GOAL_OVERFLOW` / `overflow_clarify`)**:
  - `goal_id` (`g1..g6`), `op` (`36` `GOAL_OPS`), `args` (`@num_i`, `@res_j`, `@const_*`), `arg_reversed` (`bool`), `direction`, `unit_in`, `unit_out`
  - `cond_type` (`9` `COND_TYPES`), `cond_lhs`, `cond_rhs`, `cond_fallback`
  - `depends_on` (`list[str]`, strictly backward DAG edges `g_j` where `j < i`)
  - `parallel_vs_seq` (`single | parallel | sequential | mixed`), `is_user_goal`, `is_supporting_op`, `report_to_user`, `clarify_reason`, `evidence_span`
- **`clarify_reason` (`8` classes)**: `NONE`, `MISSING_INFO`, `MISSING_UNIT_OR_RATE`, `AMBIGUOUS_REFERENCE`, `CONTRADICTORY_CONSTRAINTS`, `UNSUPPORTED_ASSUMPTION`, `DIVISION_BY_ZERO`, `GOAL_OVERFLOW`.
- **`expected_outputs`**: Executed directly via `execute_semantic_ir_sympy(ir)` (deterministic SymPy exact rational arithmetic).

## 3. Selective Backward Verification Interface (`m15_16_2_verification.py`)
Separately evaluates:
1. `f1_math_issues`: arithmetic validity, division-by-zero, numeric consistency.
2. `f2_semantic_issues`: invalid/forward DAG dependencies, distractor-operand leakage, missing multi-output flags, dropped conditional cues, goal overflow (`>6` goals).
3. `selective_backward_verify(question, ir, min_repair_conf=0.92)`: preserves correct predictions and repairs only high-confidence unambiguous structural/clarification mismatches.
