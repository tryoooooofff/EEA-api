# M15.4 Pilot — Goal Completion & Sequential Execution Report

**Status**: **VERIFIED** (`eval_m15_4_ab.py`, `test_m15_4_pilot.py`)

---

## 1. Architecture Summary (Isolated in `training/nla/m23-uir/m15_4_pilot/`)

1. **`GoalInventory` (`m15_4_goal_inventory.py`)**:
   - Explicitly separates `requested_outputs` (`report_to_user=True`), `intermediate_goals` (`report_to_user=False`), and `depends_on` edges.
   - Supports 7 explicit per-goal states: `PENDING`, `READY`, `RUNNING`, `COMPLETE`, `FAILED`, `BLOCKED`, `NEEDS_CLARIFICATION`.
   - Completing one goal unlocks only downstream goals whose `depends_on` are all `COMPLETE`; completing Goal 1 never terminates the task when other goals remain `PENDING`/`READY`.
2. **Independent `CompletionGate` (`m15_4_completion_gate.py`)**:
   - Inspects structured `GoalInventory` + `OutputSlot` state rather than scalar `[ans]` or natural-language `"finished"`.
   - Enforces: zero `PENDING`/`READY`/`RUNNING` goals, satisfied `depends_on` in topological execution order (`dep.executed_seq_pos < goal.executed_seq_pos`), exact `len(outputs) == len(requested_outputs)`, finite verified values or explicit `missing_reason` on `failed`/`needs_clarification` slots.
3. **Dependency-Aware Sequential Executor (`m15_4_executor.py`)**:
   - Executes `inventory.next_ready_goal()` sequentially via `m13_tools.call_tool_m13` and `M15_3WorkingMemoryState`, binding upstream results (`dep_values`), stripping step-label tokens (`Step 1`, `第一天`) and distractor clauses, and running `validate_completion_gate` only after all states settle.

---

## 2. Sequential & Dependency Results on 60Q Pilot (`M15_3_C4-seed43.pt`)

| Metric | A0 (Frozen M15.3) | A1 (+Gate) | A2 (+Inventory/MultiOut) | A3 (Full Pilot) |
|---|---:|---:|---:|---:|
| **Goal Extraction Recall** | `0.5206` | `0.9783` | `0.9783` | **`0.9783`** |
| **Goal Count Accuracy** | `11/60` (`18.33%`) | `57/60` (`95.00%`) | `57/60` (`95.00%`) | **`57/60` (`95.00%`)** |
| **Goal Completion Rate** | `57/132` (`43.18%`) | `57/132` (`43.18%`) | `81/132` (`61.36%`) | **`127/132` (`96.21%`)** |
| **Premature Stop Rate (Multi, N=51)** | `44/51` (`86.27%`) | `44/51` (`86.27%`) | `29/51` (`56.86%`) | **`3/51` (`5.88%`)** |
| **Sequential Execution Accuracy (N=30)** | `0/30` (`0.00%`) | `0/30` (`0.00%`) | `1/30` (`3.33%`) | **`28/30` (`93.33%`)** |
| **Dependency Execution Accuracy (N=33)** | `0/33` (`0.00%`) | `0/33` (`0.00%`) | `1/33` (`3.03%`) | **`31/33` (`93.94%`)** |
| **Sequential Category Exact Task (N=20)** | `0/20` (`0.00%`) | `0/20` (`0.00%`) | `0/20` (`0.00%`) | **`20/20` (`100.00%`)** |

### Completion Gate Diagnostics (`A1` vs `A3`)
- **`A1` (`A0 + Gate`)**: Flagged **`51/60`** A0 runs as `INCOMPLETE` (`8` `COMPLETE`, `1` `PARTIAL_COMPLETE`), proving that an independent completion validator immediately exposes A0's silent premature stops even before adding sequential execution or multi-output assembly.
- **`A3` (Full)**: `52/60` `COMPLETE`, `8/60` `PARTIAL_COMPLETE` (matching the 4 `partial_fail` + 4 `partial_clarify` pilot questions), `0` false `COMPLETE` claims.

### Remaining Structural-Granularity Gaps in A3 (`3/60` items)
- On `m15_4_p43` & `m15_4_p49` (`combined`), `A3` computed all 3 requested outputs accurately (`exact_outputs=True`) but grouped each 2-step sub-branch (`Branch X`, `Branch Y`) into 3 branch-level goals rather than all 5 sub-goals (`goals_extracted=3` vs `gold=5`).
- On `m15_4_p51` (`control`), `A3` matched `M15_3_C4`'s fast-path neural prediction (`120`, 1 goal) rather than splitting into `2` sub-goals (`18+12` then `*4`).
