# NLA M15.13 Typed Semantic IR Specification

**Implementation**: `training/nla/m23-uir/m15_13/m15_13_semantic_ir.py`

---

## 1. Design Principles

1. **Preserve Meaning Over Keywords**: Every instruction maps to a typed graph of entities, typed numeric spans, directional relations, guarded conditions, supporting intermediate steps, and explicitly requested final outputs — never a flat bag of numbers and operator keywords.
2. **Evidence Grounding**: Every numeric span carries exact character offsets (`char_start`, `char_end`) and `raw_text`; every entity carries canonical name + cross-sentence aliases; every goal carries an `evidence_span` and human-readable `explanation`.
3. **Explicit Epistemic Distinctions**:
   - **Relevant Operand (`is_operand=True`)**: participates in an arithmetic/equation relation.
   - **Constraint Bound (`is_constraint=True`)**: bounds or triggers a conditional branch (`at least`, `at most`, `unless`, `only if`, `if <`, `if >=`).
   - **Identifier / Distractor / Historical (`is_identifier_or_distractor=True`)**: `ENTITY_ID`, `REFERENCE_ID`, `DATE_OR_TIME`, `DISTRACTOR`, `HISTORICAL` — strictly blocked from entering arithmetic operands (`validate_semantic_ir` rejects any plan binding an identifier/distractor into an arithmetic goal).
   - **Unknown Solved Variable (`EQ_*`)**: an algebraic unknown solvable from stated constraints.
   - **Missing Value (`MISSING_INFO` / `MISSING_UNIT_OR_RATE`)**: required parameter absent from the text -> must trigger clarification, never guess.
   - **Ambiguous Reference (`AMBIGUOUS_REFERENCE`)**: unresolved pronoun or duplicate entity match -> must clarify.
   - **Contradictory Constraints (`CONTRADICTORY_CONSTRAINTS`)**: unsatisfiable bounds or impossible quantities -> must flag contradiction.
   - **Unsupported Assumption (`UNSUPPORTED_ASSUMPTION`)**: requires unstated conversion/rate/entity -> must reject unsupported step.

---

## 2. Schema Fields (`M1513SemanticIR`)

- `intent`: one of `12` structured intents (`single_goal`, `sequential_chain`, `independent_parallel`, `multi_output_parallel`, `combined_dag`, `conditional_branch`, `multi_entity_chain`, `partial_clarify`, `ambiguous_clarify`, `contradiction_clarify`, `unsupported_clarify`, `overflow_clarify`).
- `numeric_spans[]`:
  - `span_id` (`@num_0`, ...), `raw_text`, `char_start`, `char_end`, `value`, `unit`
  - `numeric_type` (`15` types: `quantity`, `count`, `price`, `measurement`, `percentage`, `percentage_point`, `rate`, `entity_id`, `date`, `time`, `reference_code`, `item_code`, `distractor`, `historical`, `intermediate`)
  - `semantic_role` (`11` roles: `OPERAND`, `CONSTRAINT_BOUND`, `UNIT_FACTOR`, `PERCENTAGE`, `PERCENTAGE_POINT`, `RATE`, `ENTITY_ID`, `DATE_OR_TIME`, `REFERENCE_ID`, `DISTRACTOR`, `HISTORICAL`)
  - `associated_entity`, `is_operand`, `is_constraint`, `is_identifier_or_distractor`, `confidence`
- `entities[]`: `entity_id`, `canonical_name`, `aliases[]`, `role`, `evidence_spans[]`
- `goals[]`:
  - `goal_id`, `op` (includes `PCT_TO_TARGET`, `PCT_PT_ADD`, `PCT_PT_SUB`, `IDENTITY`, `CLARIFY`, plus all arithmetic/equation/geometry/series ops), `args[]`
  - `direction`, `unit_in`, `unit_out`
  - `cond_type` (`NONE`, `IF_GT`, `IF_GE`, `IF_LT`, `IF_LE`, `IF_EQ`, `IF_NE`, `UNLESS_GT`, `UNLESS_LT`), `cond_lhs`, `cond_rhs`, `cond_fallback`
  - `depends_on[]`, `is_user_goal`, `is_supporting_op`, `report_to_user`
  - `clarify_reason`, `evidence_span`, `explanation`
- `constraints[]`, `clarify_reason`, `unsupported_assumptions[]`, `contradictions[]`.
