# M15.5 Execution-Evidence Ledger, Simulated Stateful Tools, and Provenance Report

**Status:** `VERIFIED`  
**Modules:**  
- `training/nla/m23-uir/m15_5/m15_5_execution_ledger.py`  
- `training/nla/m23-uir/m15_5/m15_5_runtime.py`  
- `training/nla/m23-uir/m15_5/test_m15_5_suite.py`  
**Verification Artifact:** `reports/m23-uir/m15_5/eval/unit_and_regression_tests.json`

---

## 1. Execution-Evidence Ledger Architecture

Every execution step in M15.5 (`Mode B` and `Mode C`) produces an immutable `ExecutionEvidenceRecord` inside `ExecutionLedger` with:
- `goal_id`, `goal_description`, `source_span`
- `goal_origin` (`neural_e5 | neural_mode_head | deterministic_parser | hybrid_neural_plus_parser | mode_head`)
- `execution_status` (`COMPLETE | FAILED | NEEDS_CLARIFICATION`)
- `dependency_ids`
- `tool_name`, `tool_call_id` (`tc_001_g1`, ...)
- `typed_arguments`, `actual_tool_result`, `result_reference`
- `wm_update`, `verification_status`, `completion_evidence`
- `test_only_simulated` (`False` for real `m13_tools` math/tool execution; strictly `True` for `SimulatedStatefulEnv`)

### Anti-Fabrication Enforcement
1. A goal cannot be marked `COMPLETE` unless `invoke_real_m13_tool(...)` succeeded (or a neural fastpath result was recorded with explicit `m15_3_e5_cot_verified` provenance — and in `thinking` mode is cross-verified against `m13_tools`).
2. Division by zero (`m13_tools.divide(x, 0)`) or missing operands (`NEEDS_CLARIFICATION`) are recorded in the ledger with `FAILED` / `NEEDS_CLARIFICATION` status, preserving partial results for sibling goals while reporting honest failure/clarification on the broken goal.
3. On `m15_5_blind_120q.jsonl`, the **Fabricated Completion Rate** dropped from `0.0417` (`E0`/`E1`/`E3`) and `0.0333` (`E2`) to **`0.0250`** (`E4`/`E5`).

---

## 2. Test-Only Simulated Stateful Environment (`SimulatedStatefulEnv`)

To test stateful multi-step dependencies (mutation -> dependent read/update -> error preservation/rollback) without claiming live deployed actions:
- `SimulatedStatefulEnv` is strictly marked `TEST_ONLY_LABEL = "TEST_ONLY_SIMULATED_STATEFUL_ENV"` and tags every ledger entry with `test_only_simulated=True`.
- Verified in `test_m15_5_suite.py` (`test_only_simulated_stateful_tools_and_rollback: passed=True`, 4 ledger records):
  - `set_title("Ops Audit")` -> `add_to_register(x, +50)` -> `multiply_register(x, 2)` -> `x = 300.0`.
  - Dependent failure `divide_register(x, 0.0)` raised `ZeroDivisionError("division_by_zero_in_stateful_tool")` and preserved `x = 300.0` intact without corrupting state.

---

## 3. Gold-Leakage Guard (`assert_clean_runtime_input`)

Runtime refuses any payload containing evaluator-only annotation keys (`expected_goals`, `expected_outputs`, `expected_output_count`, `expected_dependencies`, `gold_answer`, `required_goals`, `expected_operation_order`) with `PermissionError("GOLD_LEAKAGE_GUARD_TRIGGERED")`.  
Verified by `test_m15_5_suite.py` (`gold_leakage_guard: passed=True`).

---

## 4. Strict Per-Field Provenance Attribution

Every `run_nla(...)` response emits explicit provenance labels:
- **`E3` (`neural_only`):** `goal_count=neural_mode_head`, `goal_descriptions=neural_e5`, `requested_output_count=neural_mode_head`, `dependencies=neural_cot`, `execution=neural_e5_and_cot`, `completion=neural_claim` (`11/120 = 9.17%`).
- **`E4` (`deterministic_only`):** all decomposition & execution via `deterministic_parser` + `m13_tools_with_ledger` + `independent_completion_gate` (`57/120 = 47.50%` v2).
- **`E5` (`hybrid`):** `goal_origin=hybrid_neural_plus_parser`, optional single-goal `m15_3_e5_cot_verified` fastpath (`normal`), and `thinking` cross-verification + `DualModeControlHead` telemetry (`58/120 = 48.33%` normal / `57/120 = 47.50%` thinking v2).
