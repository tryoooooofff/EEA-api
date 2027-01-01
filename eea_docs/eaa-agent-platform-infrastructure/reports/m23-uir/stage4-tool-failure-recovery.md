# Stage 4 Tool-Failure-Recovery Protocol — NLA M23-UIR

**Status: Partially completed.** Structured error taxonomy and recovery control-flow: **Completed**.
Give-up recovery (`tool_failure_recovery`, pilot family): **Completed**, pilot's 0.000 → 0.162–0.457
mean exact match. Retry-then-succeed recovery (`tool_failure_recovery_retry`, new Stage 4 family):
**Implemented but not trained to convergence** — infrastructure proven correct (100% oracle), but no
trained architecture exceeds 0.21 mean exact match; flagged as an open gap, not closed this stage.

## 1. Structured tool-observation/error protocol (Part VI item 6)

The pilot's tool results were `ok: bool` + a free-text `error: string | None`. Stage 4 adds a closed,
bounded taxonomy (`s4_state.py`):

```
ERROR_TYPES = ["none", "division_by_zero", "invalid_arguments", "empty_operand_list", "unsupported_operation"]
RETRYABLE_ERRORS = {"invalid_arguments"}
```

`classify_error()` (`s4_dataset.py`) maps the real deterministic tool registry's (`m23_tools.py`,
unchanged, production-safety-preserved) error strings onto this taxonomy at generation time, and the
same classification is available to the free-running evaluator via each `ToolResult`'s `error_type`/
`retryable` fields. This replaces "ok or not" with a structured signal a planner could, in principle,
condition retry decisions on (division-by-zero and unsupported-operation are modeled as genuinely
unrecoverable; invalid-arguments as fixable by correcting the operands and retrying — Part IV: "do not
retry non-retryable operations").

**Known minor inconsistency** (documented in `stage4-root-cause-analysis.md` §7, not yet fixed):
`classify_error()` marks `empty_operand_list` as `retryable=True`, but `RETRYABLE_ERRORS` omits it. This
has no observable effect on any currently-generated family (see §3) but should be reconciled before the
taxonomy is extended.

## 2. The pilot's one failure family: give-up recovery

`fam_tool_failure_recovery` (unchanged from the pilot) scripts a genuine division-by-zero failure
followed by a **give-up** (`mark_unresolved`) — Stage 4's Bug C (chain root-cause doc) was that the
pilot's evaluator skipped the gold `replan` step between the failed observe and the verify step, making
this family structurally unscoreable regardless of model quality. With Bug C fixed, this family now
scores (free-running test split, mean across 3 seeds): **A 0.457, B 0.457, C 0.162** — a real
improvement from the pilot's 0.000, though C in particular clearly has not learned the recovery pattern
reliably (0.000 on 2 of 3 seeds).

## 3. The new family: retry-then-succeed recovery

The pilot's single failure family never demonstrated the other half of a realistic recovery loop: a
**retryable** error, a corrected retry, and a successful second attempt. `fam_tool_failure_recovery_retry`
(new, this stage) was added to close that gap.

**Design iteration (documented as a real failure-driven cycle, Part II discipline):**
- **Draft 1** used a variadic tool (`mean`/`median`) called with **zero operands**, intending to
  reproduce `empty_operand_list`. **Discarded** after `s4_deterministic_baseline.py`'s oracle
  regression caught that `resolve_tool_operands` (correctly, post-Bug-A-fix) ignores the model's
  `operand_a`/`operand_b` predictions for variadic tools and always recomputes "every known value" —
  so this failure mode could never be reproduced by the free-running harness regardless of what any
  model predicts. This family would have been structurally untestable; see
  `stage4-root-cause-analysis.md` §6 for the full diagnosis.
- **Draft 2 (shipped)** uses `lcm` (non-variadic — its operand refs genuinely are what the harness
  resolves) with a textually-grounded decoy zero value ("Ignoring the 0 defective units, what is the
  LCM of {a} and {b}?"). The scripted gold first attempt calls `lcm(0, a)`, which the real deterministic
  tool genuinely rejects (`invalid_arguments`, `retryable=True`); the gold `replan` step is followed by
  a corrected `lcm(a, b)` call, which succeeds. Verified end to end by
  `s4_tests.py::test_tool_failure_recovery_retry_first_attempt_genuinely_fails_second_genuinely_succeeds`,
  which independently calls the real tool registry on both operand sets and confirms the fail/succeed
  split holds for every generated row.

**Infrastructure correctness:** the oracle baseline reaches **35/35 (1.000) exact match** on this
family on every split (train/validation/test/acceptance) — the dataset and control-loop mechanics for
this family are proven correct independent of any trained model.

**Trained-model result (free-running, test split, mean across 3 seeds): A 0.000, B 0.210, C 0.143.**
This is the weakest family in the entire Stage 4 benchmark (see `stage4-benchmark-results.md` §2 for
the full table) — notably **worse than the give-up family it was designed to complement**, and
architecture A (the best-performing architecture overall, 55.5% average exact match) scores exactly
0.000 on it across all 3 seeds. Root-cause hypothesis (not yet discriminated between, flagged as
**Inconclusive**, next session's priority): (H1) the family is genuinely harder — it requires the model
to predict a *specific wrong-looking-but-scripted* first call, recognize the resulting error, and then
predict a *different* correct second call, i.e. two distinct operand-selection decisions conditioned on
different state, with only 260 training examples (fewer than other chain families get via the 6-wording
multiplier applied per-family, since this family's structural script is fixed); (H2) the decoy zero
value's textual grounding ("Ignoring the 0 defective units...") may not be learned as salient by the
language branch, so the model fails to predict the *intentionally-wrong* first call at all and instead
goes straight for the correct operands, producing a goal that doesn't match the gold step-by-step
trajectory (and is scored as a mismatch) even though the resulting *value* would have been right — a
scoring/labeling-granularity artifact `score_episode`'s current exact-match definition (full trajectory
shape, not just final value) would need inspecting to confirm or rule out.

## 4. Summary

| Family | Pilot EM | Stage 4 mean EM | Status |
|---|---|---|---|
| `tool_failure_recovery` (give-up) | 0.000 | 0.357 (A 0.457 / B 0.457 / C 0.162) | **Completed** |
| `tool_failure_recovery_retry` (retry-then-succeed) | n/a (new) | 0.118 (A 0.000 / B 0.210 / C 0.143) | **Implemented but not trained to convergence — open gap** |

Structured taxonomy and bounded retry control flow (Parts IV/VI): **Completed** and exercised by both
families and the oracle. Reliable model-learned recovery behavior: **Partially completed** — one of two
recovery shapes learned reasonably well, the harder retry-then-succeed shape remains an open failure
mode for future iteration (candidate next step: dedicated mixed-trajectory oversampling of this one
family, per the free-running-training experiment C design in `stage4-free-running-training.md`).
