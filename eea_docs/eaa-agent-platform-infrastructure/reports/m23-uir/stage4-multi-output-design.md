# Stage 4 Multi-Output Representation & Goal Manager Design — NLA M23-UIR

**Status: Completed** (multi-output representation) / **Implemented** (Goal Manager, orchestration
layer only — see §3 Design Decision for scope).

## 1. Multi-output representation (Part V item 5, first half)

The pilot's `RequestedOutput`/`EpisodeState` dataclasses (`m23_state.py`, reused unchanged by Stage 4's
`s4_state.py`) already satisfy the directive's core requirement: an episode holds a **list** of typed
outputs, each independently tracked (`id`, `type`, `status`, `value`), rather than PlannerV1/V2's
single flat `answer: string` / `resultNode` (root-caused in Stage 1, see `00-stage0-stage1-audit.md`).
`EpisodeState.to_json()` exposes `pending_goals`, `available_results`, `completed_steps`,
`error_states`, and `unresolved_questions` as separate structured fields — i.e. the "scratchpad" the
directive's Part V asks for was already built in Stage 2/3 and needed no redesign. Stage 4's only
change to the representation itself is `MAX_STEPS` (20→26, to fit the longest new chain families) and
the new `ready_to_verify` / `note_observation` action split (Bug B fix, see
`stage4-root-cause-analysis.md` §4) — both additive, not structural changes.

**Status: Completed** — carried over from Stage 2/3 design, verified still sufficient for all 13
Stage 4 families (0 integrity errors across 4,745 generated rows, `s4_dataset.py`'s `verify_rows()`).

## 2. Status taxonomy, as trained

`OUTPUT_STATUSES = ["none", "pending", "resolved", "unresolved"]` (`s4_state.py`) remains the model's
**trained prediction target** — the per-step classification head that feeds `build_step_features`'s
memory encoding. This is deliberately narrower than the 7-state machine requested in Part V's text; see
the Design Decision below for why that gap is closed at the orchestration layer instead of by adding
classification heads.

## 3. Goal Manager (Part V item 5, second half)

**Design decision (orchestration-layer instrumentation, not a new model head).** A genuine 7-state
machine (Pending / Ready / Running / Completed / Failed / Blocked / Needs-clarification) requires
distinguishing, e.g., "selected but not yet attempted" (Ready) from "mid-chain" (Running), and "gave up
after a real failed attempt" (Failed) from "ran out of step/call budget with no verify decision"
(Blocked) — distinctions that are **fully recoverable, after the fact and deterministically**, from
signals the free-running control loop already observes (has this goal been selected yet; has a tool
call been attempted; did that attempt's outcome reach a terminal verify decision or run out of budget).
Adding 3 more classification values to a per-step head at 300K-parameter budget, to predict something
the control loop can already derive for free, was judged not worth the added parameter/data cost this
stage — so `GoalManager` (`s4_state.py`) is implemented as a **deterministic lifecycle tracker driven
by the control loop's own existing event hooks**, not a new trainable output.

**State machine implemented** (`s4_state.py`, class `GoalManager`):

```
pending --select()--> ready --start_running()--> running --complete()--> completed
                         |                          |  \--fail()--> failed
                         |                          \----block()--> blocked
                         \--needs_clarification()--> needs_clarification
```

Illegal transitions raise an `AssertionError` immediately (e.g. `completed` cannot transition further)
— a bug in the calling control loop fails loudly instead of silently corrupting the diagnostic state
distribution.

**Wiring** (`s4_evaluator.py`'s `EpisodeSimulator.run()`): one `GoalManager` per episode.
- `plan` selecting a goal → `select()` (pending→ready).
- First tool-call attempt for that goal, if `tool != "none"` → `start_running()`; a second/third/...
  attempt within the same goal (a chain link, or a retry after failure) → `continue_running()`.
- First tool-call attempt, if `tool == "none"` (the model immediately declines a tool — the
  `ambiguous` family's shape) → `needs_clarification()`, distinguishing "never tried" from "tried and
  failed."
- Exhausting `MAX_TOOL_CALLS_PER_GOAL` or `MAX_STEPS` mid-chain with no verify decision reached →
  `block()`.
- `verify`→`bind_output` (success) → `complete()`.
- `verify`→`mark_unresolved`, or replan-budget exhaustion, or an unexpected verify action, **after at
  least one real tool attempt** → `fail()`.

**Verification:** `evaluate_checkpoint` (`s4_evaluator.py`) now tallies `goal_states` and
`goal_states_by_family` into every evaluation report. On the test split, aggregated across all 9
Stage 4 checkpoints (A/B/C × seeds 17/29/43 — 4,095 goal instances total): **completed 4,539 (80.5%),
failed 697 (12.4%), blocked 253 (4.5%), needs_clarification 152 (2.7%)** — note these are summed across
9 independent model runs, not 4,095 unique goals; see `checkpoints/stage4/stage4-evaluation-report.json`
→ `goal_states`. This confirms the richer state machine surfaces real, distinct failure modes
(`failed` vs. `blocked` are materially different diagnoses: a model that tried and gave up vs. one that
got stuck mid-chain) rather than collapsing everything into one "unresolved" bucket the way the 4-value
status does.

The oracle baseline (`s4_deterministic_baseline.py`, which subclasses `EpisodeSimulator` and inherits
`run()` unchanged) exercises the same state machine; on the 100%-exact-match oracle run, every goal
reaches either `completed` or (for `ambiguous`, `tool_failure_recovery`'s designed-to-fail attempt, and
`tool_failure_recovery_retry`'s first attempt) the expected non-`completed` terminal state, confirming
the state machine's transition rules are consistent with every gold trajectory in the dataset, not only
with model predictions.

**Classification:** **Implemented but not trained** (as a model output) / **Completed** (as an
orchestration-layer instrument, used in this stage's own evaluation reporting and available to any
future production integration that wants a reason code, not just "unresolved").
