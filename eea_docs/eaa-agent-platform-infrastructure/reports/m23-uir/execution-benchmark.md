# Execution Benchmark — NLA "M11 Unified Intelligence Research"

> **PATH REDIRECTION NOTICE (restated).** Requested paths `training/nla/m11/` / `reports/m11/` are
> occupied by the unrelated, completed "NLA M1.1" milestone. This is the requested
> `execution-benchmark.md`, produced instead under `reports/m23-uir/`.

**Status: Completed.** Covers planning (goal selection), tool-selection, argument/operand selection,
schema accuracy (action-grammar validity), dependency handling, replanning/failure-recovery, and
completion detection, per Part IX. Two evaluation regimes reported side by side, since they tell very
different stories (see `300k-pilot-experiments.md` Sec 4 for why both are necessary).

## 1. Teacher-forced per-step accuracy (diagnostic — model fed ground-truth state at every step)

Final-epoch validation accuracy, from `training/nla/m23-uir/checkpoints/pilot-training-log.jsonl`:

| Arch | Seed | tool-selection | operand_a | operand_b | goal (planning) | done (schema: completion signal) |
|---|---|---:|---:|---:|---:|---:|
| A | 17 | 0.980 | 1.000 | 1.000 | 0.993 | 1.000 |
| A | 29 | 0.997 | 1.000 | 1.000 | 1.000 | 1.000 |
| A | 43 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 |
| B | 17 | 0.922 | 0.923 | 0.982 | 1.000 | 1.000 |
| B | 29 | 0.943 | 0.952 | 0.975 | 0.961 | 0.991 |
| B | 43 | 0.911 | 0.939 | 0.991 | 0.948 | 1.000 |
| C | 17 | 0.926 | 0.931 | 0.998 | 0.971 | 1.000 |
| C | 29 | 0.894 | 0.927 | 0.982 | 0.972 | 1.000 |
| C | 43 | 0.912 | 0.942 | 1.000 | 0.978 | 1.000 |

All three architectures look excellent here (89–100% on every execution head). **This is exactly the
diagnostic trap `300k-pilot-experiments.md` Finding 1 warns about** — PlannerV1/V2 also looked fine on
narrow training-distribution metrics before scoring ~1.5/10 in real multi-request use (Stage 1 audit).
Teacher forcing feeds the model ground-truth state-so-far at every step, which is why these numbers
must never be read as "the execution module works" on their own.

## 2. Free-running execution mechanics (the real test)

From `300k-pilot-experiments.md` Sec 6, `resolved_value_accuracy` (of the outputs the model resolved,
was the computed VALUE correct — the purest test of "tool selection + operand selection + ref-table
bookkeeping, all chained correctly"):

| Arch | mean | stdev |
|---|---:|---:|
| A | 0.258 | 0.027 |
| B | 0.238 | 0.045 |
| C | 0.262 | 0.030 |

**≈24–26% of resolved values are correct under free-running execution**, against 89–100% teacher-forced
tool/operand accuracy — the single clearest, most quantified illustration in this whole pilot of why
teacher-forced metrics cannot be trusted as an execution-capability benchmark on their own.

## 3. Dependency handling (`dependent_two_output` family — second output reuses the first's result)

| Arch | seed 17 | seed 29 | seed 43 |
|---|---:|---:|---:|
| A | 0.000 | 0.000 | 0.000 |
| B | 0.000 | 0.000 | 0.000 |
| C | 0.000 | 0.000 | 0.000 |

**0.000 end-to-end exact match across every architecture and every seed.** This is a clean, confirmed,
reproducible execution-mechanics failure — not noise. Per `300k-pilot-experiments.md` Finding 3, this
family's `type_accuracy` is often perfect (the model knows two outputs of the right TYPES are wanted);
the failure is specifically in correctly chaining the first tool result forward as the second call's
operand. Logged in `300k-failure-analysis.md` Sec 3 as the top-priority Stage 4 target.

## 4. Replanning / failure recovery (`tool_failure_recovery` family — a forced division-by-zero)

| Arch | seed 17 | seed 29 | seed 43 |
|---|---:|---:|---:|
| A | 0.000 | 0.000 | 0.000 |
| B | 0.000 | 0.000 | 0.000 |
| C | 0.000 | 0.000 | 0.000 |

Also 0.000 across the board. The harness-level `bind_ref_mismatch_fallback` /
`unexpected_verify_action_bind_output` anomalies recorded in `300k-pilot-experiments.md` Finding 4
(e.g. 122 and 35 respectively out of 420 episodes for C seed 17) are the mechanistic symptoms of this:
the harness correctly REFUSED to bind a value after a failed tool call rather than fabricating one
(Part V's hard constraint was honored by construction — see `m23_evaluator.py`'s verify-phase branch
for `not result.ok`), but the model itself did not reliably recover via `replan` and retry; it is
flagged, not silently masked, every time this happens.

## 5. Completion detection (did the model correctly know when it was/wasn't done)

A separate ad hoc check (comparing the model's final output-set completeness against ground truth's
completeness, independent of whether individual VALUES were correct):

| Arch | seed 17 | seed 29 | seed 43 |
|---|---:|---:|---:|
| A | 1.000 | 1.000 | 0.917 |
| B | 1.000 | 1.000 | 1.000 |
| C | 1.000 | 1.000 | 1.000 |

**Completion/termination detection is NOT the bottleneck** — all three architectures correctly judge
"am I done" 92–100% of the time. The gap is entirely in WHAT the model produces while it is still
working (Sec 2–4 above), not in knowing when to stop.

## 6. Schema / action-grammar validity

Every action the model emits is drawn from the same bounded, closed grammar the gold data uses
(`m23_state.ACTIONS`/`TOOLS`/ref classes) — by construction, there is no "invalid schema" failure mode
possible (the model can only ever emit a member of the fixed action/tool/ref vocabulary). What CAN
happen, and is tracked, is a VALID-but-contextually-wrong action (e.g. `bind_output` immediately after a
failed tool call) — these are the anomaly counts in Sec 4 above, logged by `m23_evaluator.py`, never
silently corrected without being counted.
