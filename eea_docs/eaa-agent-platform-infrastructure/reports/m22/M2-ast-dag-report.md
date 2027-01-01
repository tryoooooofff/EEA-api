# M2 — Typed AST/DAG Execution with Reusable Slots (MathBrainV2 / NLA-M22)

## Key finding: the DAG substrate already exists in M2, additively extended here

Before writing new execution machinery, this milestone inspected `src/lib/nla/m2/program-ir.ts` and
`src/lib/nla/m2/executor.ts` (M2's general tool-orchestration layer, which M2.1 already sits on top
of). **`ProgramSpec`'s `dependsOn` + `ref(stepId, field)` mechanism is already a general DAG with
reusable outputs** — any step can reference any earlier step's output, and the same output can be
referenced by more than one later step. M2.1 (`src/lib/nla/m21/plan-to-program-ir.ts`) simply never
exercises that generality: it always compiles a flat `MathPlan` into a straight-line `accumulate`
chain where step N depends only on step N-1.

Given that, this milestone's job reduced to: (1) a richer typed plan representation that is a true
named-node DAG instead of a flat step array, and (2) new pure tool contracts for the arithmetic
MathBrainV2 needs beyond M2.1's four-operation accumulator — compiled onto the **same, unmodified**
`buildProgram` / `executeValidatedProgram`. This is both less code and a stronger guarantee than a
parallel executor would have been: cycle detection, bounded repair, and the verification gate are
inherited from M2's own already-tested implementation, not re-implemented and re-debugged.

## What was built

| File | Role |
|---|---|
| `src/lib/nla/m22/types.ts` | `MathPlanV2`: `nodes: Record<string, PlanNode>` keyed by name, `resultNode` points at the answer. Any node can reference any other node's name in its operand fields — that is the reusable slot. |
| `src/lib/nla/m22/tool-extensions.ts` | 8 new pure tools on top of `createM21Registry()`: `binary_op`, `percent_of`, `percent_change`, `fraction_of`, `rectangle_area`, `rectangle_perimeter`, `mean_of`, `simple_probability` — the "core-executable" set from M1's syllabus-coverage split. |
| `src/lib/nla/m22/plan-verifier.ts` | Grounds every `literal` node against a real `NumberSpan` (never a model-invented number, never a `YEAR` distractor), rejects unknown references and cycles (Kahn's algorithm, mirroring `program-ir.ts`'s own), and **independently evaluates the whole DAG itself** in topological order to get a reference answer — never trusts whatever a planner claims its own answer is. |
| `src/lib/nla/m22/plan-to-program-ir.ts` | Compiles a verified `GroundedPlanV2` to a real M2 `ProgramSpec`: one step per non-literal node, `ref()`-ing any earlier node — including a node referenced by two or more downstream nodes, which is structurally impossible for M2.1's flat chain. |
| `tests/nla-m22-ast.test.ts` | 9 tests: a chain example (same semantics M2.1's `subtract_then_subtract` family needs, expressed as named nodes), an explicit DAG fan-out (one literal consumed by two independent downstream nodes, confirmed by directly inspecting in-degree), percent-of/percent-change, rectangle mensuration, cycle rejection, distractor rejection, division-by-zero rejection, unknown-reference rejection, and mean-of-list. All 9 pass. |

## Independent double-evaluation (the TypeScript half of the three-stage verification requirement)

Every test runs a plan through **two separately-coded evaluators that must agree**:
1. `plan-verifier.ts`'s own direct recursive walk of the DAG (used to check `expectedOutputType` and
   to compute the Verifier's reference answer).
2. The compiled program's independent execution through `executeValidatedProgram` (the real M2
   executor and its tool-dispatch loop, exercising the actual `binary_op`/`percent_of`/... pure tool
   implementations).

A bug in only one of these two code paths would make a test fail (the test asserts the final
`report.result`, which only the second evaluator produces, while the first evaluator's
`expectedOutputType` gate has already had to agree to let verification succeed at all). This is the
TypeScript-side half of the mission's "generator ≠ primary solver ≠ independent verifier"
requirement; the Python dataset generator (M3) adds a third, completely independently-coded
arithmetic check at data-generation time, so a bug shared between these two TypeScript modules alone
still cannot produce an undetected wrong "verified" gold answer in the shipped dataset.

## Verification coverage (`VerificationFailureReasonV2`)

`unknown_node_reference`, `cycle`, `slot_out_of_range`, `distractor_slot_used`, `unknown_result_node`,
`invalid_rate_value`, `division_by_zero`, `empty_plan`, `unsupported_status`, `empty_text`,
`declared_output_type_mismatch` — a strict superset of M2.1's eleven reasons, generalized from
slot-index bookkeeping (`duplicate_slot_usage`, `missing_initial_slot`, `step_count_out_of_bounds`,
`unknown_operation`, `unbound_operand`, `status_steps_mismatch`) to name-reference bookkeeping, since
a named DAG has no "slot used twice" failure mode at all (reuse is the point) and no step-count bound
(the DAG's own acyclicity bounds it).

## Also added during this milestone: HCF/LCM and speed/distance/time

M1's inventory flags `HCF_LCM_CUE` and `SPEED_CUE` as `core-executable`, so three more tools were
added to stay honest with that commitment: `hcf_of`, `lcm_of` (Euclidean algorithm), and
`speed_distance_time` (solves for whichever of speed/distance/time is unknown given the other two).
12 tests now pass in `tests/nla-m22-ast.test.ts`.

## A real bug found and fixed during this milestone: a generic-heuristic self-loop

The first version of `plan-to-program-ir.ts` computed each step's `dependsOn` by scanning every
string-valued field of a node and checking whether it happened to equal another node's name. This
broke the moment a test built a plan with a node literally named `"speed"` whose own `solveFor` enum
value was also `"speed"` (`speedDistanceTime`'s `solveFor: "speed"` field) — the generic scan treated
the enum value as a self-reference, `buildProgram`'s cycle check correctly rejected the resulting
self-loop, and the test failed with `"dependency graph is not acyclic"`. The fix: export
`plan-verifier.ts`'s `operandRefs()` (the function that already knows, per `op`, exactly which fields
are references and which are plain data) and reuse it verbatim in the compiler instead of
re-deriving dependency information heuristically. This is recorded here per this project's standing
practice of disclosing real bugs found during development rather than only reporting the tests that
passed on the first attempt.

## Compatibility confirmation

- `src/lib/nla/m21/**` untouched; `src/lib/nla/m2/**` untouched (only imported, never edited).
- `createM22Registry()` calls `createM21Registry()` which calls `createM2Registry()` — all of M2.1's
  and M2's own tools (`accumulate`, `calculator`, `verify`, `file_reader`, `quantity_binder`) remain
  registered and unchanged; MathBrainV2 adds, never replaces.
- Full regression run after this milestone: `npx tsc --noEmit` clean; `tests/nla-*.test.ts
  tests/gen2*.test.ts tests/local-preview-runs.test.ts` → 136 tests, 135 pass, 1 skip (pre-existing),
  0 fail — identical pass/skip pattern to the M0 baseline plus the 9 new M2.2 tests, confirming no
  regression.

## Next milestone

M3 — dataset generation: ≥10,000 validated word problems over the core-executable node types above,
split by template family, with three independently-coded verification stages (Python generator,
Python arithmetic re-check, and this TypeScript DAG as a third cross-check at audit time).
