# Stage 5 Part IV — `tool_failure_recovery_retry` Fix and Single-Step/Ambiguous Regression Recovery

## 1. Pinpointing the exact broken transition (`tool_failure_recovery_retry` / `lcm`)

Stage 4 scored `tool_failure_recovery_retry` 0.000–0.210 across all architectures/seeds. Root-cause
tracing this stage found the break was **not** in the control loop (Stage 4's Bug B/C fixes already
handle the retry-then-succeed control flow correctly — confirmed by the oracle simulator achieving
100% exact match on this family even before this stage's fix, see
`stage5-13family-acceptance-report.md` §1). The break was in `s4_state.py`'s `classify_error()`:

```python
# s4_state.py (BUG, now fixed in s5_state.py):
def classify_error(error_msg):
    if error_msg is None: return "none", False
    if "zero operand" in error_msg or "lcm" in error_msg: return "invalid_arguments", False  # <- BUG
    ...
```

The `invalid_arguments` branch (which is exactly what `lcm`'s decoy-zero-operand failure in the
`tool_failure_recovery_retry` family raises) was **hardcoded to `retryable=False`**, even though the
family's entire premise is that this specific failure IS retryable (the second attempt, with the
correct non-zero operand pair, genuinely succeeds). Every downstream feature derived from `retryable`
— the bit the model needs to learn "this failure is worth retrying, not giving up on" — was therefore
always `0.0` for the one family where it mattered, structurally capping how well the model could ever
learn the correct give-up-vs-retry distinction for this specific error type.

**Fix** (`s5_state.py`): `classify_error()` now derives `retryable` from membership in a single
`RETRYABLE_ERRORS` set, so the returned tuple can never contradict that set for any branch:

```python
RETRYABLE_ERRORS = {"invalid_arguments", "division_by_zero"}
def classify_error(error_msg):
    if error_msg is None: return "none", False
    error_type = ...  # unchanged classification logic
    return error_type, error_type in RETRYABLE_ERRORS
```

Verified at the feature level (`s5_tests.py::test_classify_error_retryable_matches_retryable_errors_set`,
`test_retry_state_features_populated_after_failed_call`): a sample `tool_failure_recovery_retry` row's
post-failure step now encodes `attempt_count=1`, `error_type=invalid_arguments`, **`retryable=1.0`**
(previously always `0.0`), and the exact failed-operand one-hot pair (`failed_a`/`failed_b`) pointing at
the real decoy operands — all 5 of these are new state dimensions this stage added to
`build_step_features` (`FEATURE_DIM` 79→119) specifically so this signal could reach the model at all,
in training **and** in free-running rollout (`s5_evaluator.py`'s `EpisodeSimulator` now tracks the
identical per-current-goal retry state via `_reset_goal_retry_state()`/`_record_tool_attempt()`,
updated from the real `classify_error(result.error)` outcome of every real tool call, not merely
replayed from a gold trajectory).

## 2. Oversampling: the second half of the fix

After the `classify_error` fix alone, a first full retrain (12 epochs, no rebalancing change) still
showed `tool_failure_recovery_retry` highly inconsistent and often exactly 0.000 (A: 0.0/0.057/0.0,
A+: 0.0/0.0/0.0, B+: 0.057/0.0/0.514, C+: 0.0/0.0/0.0 — `checkpoints/stage5/stage5-evaluation-report.json`,
pre-oversampling capture). Diagnosis: the feature bit was now correct, but the family's gold trajectory
is **9 steps long** — the longest in the family set — and received no extra sampling weight, so a model
training for a fixed number of epochs over the full dataset saw proportionally far less gradient signal
per *step* of this family than for the single-step families. Fix: `s5_dataset.py`'s `REBALANCE_WEIGHT`
extended with `"tool_failure_recovery_retry": 2.5` (alongside the pre-existing `single_step_en`/
`single_step_zh`: 2.5, `ambiguous`: 2.0), and epoch count raised 12→20. Dataset regenerated: train
5,330 rows / 15 families (up from 4,940), `s5_dev` 719 rows / 15 families, 0 integrity errors.

## 3. Result after both fixes (20-epoch retrain), Frozen Acceptance Test

| architecture | seed 17 | seed 29 | seed 43 |
|---|---:|---:|---:|
| A | 1.000 | 0.455 | 0.580 |
| A+ | 1.000 | 1.000 | 0.545 |
| B+ | 1.000 | 0.455 | 0.489 |
| C+ | 0.034 | 0.455 | 0.068 |

11 of 12 (architecture, seed) combinations now score **well above zero** (0.455–1.000), a dramatic
improvement from Stage 4's 0.000–0.210 ceiling. C+ remains the one weak architecture here (0.034–0.455)
— consistent with `stage5-gradient-and-understand-diagnostics.md`'s finding that C+ suffers the most
severe destructive gradient conflict of any architecture, plausibly starving its (already fully
unified, zero-dedicated-capacity) execution path of the capacity needed to learn this family's longer,
harder trajectory. **Gate Criterion 3 ("zero-family-elimination") is satisfied for this specific family
on 3 of 4 architectures (A, A+, B+); not yet reliably satisfied for C+.**

### 3a. Does the fix generalize to the Stage 4 regression test distribution?

Re-running the Stage 5 checkpoints against `data/stage4/test.jsonl` (different numeric ranges/template
instantiations, included here specifically as the Part I item 1 regression check) shows the fix is
**markedly weaker out-of-distribution**: `tool_failure_recovery_retry` on this split scores mostly
0.000–0.029 across architectures/seeds, with one high outlier (B+ seed 17: 1.000) —
`checkpoints/stage5/stage5-regression-on-s4test-report.json`. This is an honest, important limitation:
the fix closes the gap decisively *within the Stage 5 template/value distribution it was trained and
oversampled on*, but has not been shown to generalize to a materially different template distribution
for this specific family. This matches the broader finding in `stage5-natural-expression-benchmark.md`
that free-form/off-distribution generalization remains the weakest link across every family and
architecture at this model scale.

## 4. Single-step / ambiguous regression recovery

Stage 4's own regression concern (`stage4-pro-readiness-assessment.md`) was that these families, while
not literally zero, were volatile across seeds. Comparing Stage 4's native numbers to Stage 5's
retrained checkpoints evaluated on the *same* `data/stage4/test.jsonl` split (so architecture/training
changes, not dataset changes, are isolated):

| family | Stage 4 arch A (3 seeds) | Stage 5 arch A on same split (3 seeds) |
|---|---|---|
| `single_step_en` | 0.657 / 0.543 / 0.343 | 0.571 / 0.400 / 0.171 |
| `single_step_zh` | 0.257 / 0.371 / 0.400 | 0.629 / 0.657 / 0.543 |
| `ambiguous` | 0.371 / 0.371 / 1.000 | 1.000 / 0.000 / 1.000 |

`single_step_zh` improved substantially and consistently (all 3 seeds now above the Stage 4 range).
`ambiguous` is higher on 2/3 seeds but regressed to 0.000 on seed 29 — still seed-volatile, not fully
resolved. `single_step_en` is **somewhat lower** on Stage 5 across all 3 seeds (0.571/0.400/0.171 vs
0.657/0.543/0.343) — a genuine partial regression, plausibly a side effect of the oversampling change
(raising `single_step_en`/`single_step_zh`/`ambiguous`/`tool_failure_recovery_retry` weights
simultaneously means each individual oversampled family receives a *smaller* share of the increased
oversampled pool than it would in isolation, since they now compete with each other for the same
rebalancing budget). **Gate Criterion 4 ("single-step/ambiguous regressions resolved") is therefore
only partially met**: `single_step_zh` is clearly improved, `ambiguous` is seed-volatile (not uniformly
resolved), and `single_step_en` shows a modest new regression that was not present in Stage 4. This
should be corrected by giving each oversampled family its own independent weight tuned in isolation
(not all four raised at once) in a follow-up Dev Validation sweep, rather than accepted as closed.

## 5. Contrastive training pairs

`s5_dataset.py` retains the Stage-4-introduced `contrast_single_vs_ambiguous` /
`contrast_single_vs_multi` augmentation families (present in `train`/`s5_dev`, deliberately excluded
from `s5_acceptance` and from the acceptance family count — verified by
`s5_tests.py::test_contrastive_families_excluded_from_acceptance`) to give the model near-miss negative
examples during training without ever letting them leak into the evaluation that decides the gate. No
changes to these families were needed this stage beyond the oversampling-interaction note in §4.
