# Stage 6 Continuation — Priority 2: A++/A+++ Closed-Loop Feedback Intervention Tests

**Status: closed-loop feedback CONFIRMED to produce genuine, real-time forward-pass information flow
(not merely nonzero gradient) in A++/A+++, with a precisely characterized timing distinction from A+'s
one-step-delayed memory loop and A's total insensitivity. No gold-label leakage found. A real bug was
found and fixed IN THE AUDIT SCRIPT ITSELF during this work (documented in Section 4) — a cautionary
example of exactly the kind of error this audit exists to catch.**

Reproducible artifact: `training/nla/m23-uir/scripts/s6_feedback_intervention_test.py`, raw numbers at
`training/nla/m23-uir/checkpoints/stage6/feedback-intervention-results.json`.

## 1. What was already proven, and what this audit adds

Stage 6 Part IV proved via `torch.autograd.grad` that A++/A+++'s failure-feedback gradient is nonzero
ONLY on `RETRY_FEATURE_SLICE` — a real gradient PATH exists, isolated to the intended feature slice.
That does **not** prove that, in an actual forward pass, changing what execution observed about a tool
call measurably changes the Language Specialist's subsequent representation or predictions — a
gradient can exist on paper while the actual activations a real rollout produces stay numerically
indistinguishable in practice (e.g. if the feedback sub-network's weights happened to be near-zero).
This audit tests the **forward pass directly**: matched step-feature vectors that vary ONLY the
execution observation, run through real `forward_step` calls, comparing the resulting language hidden
state and output logits.

## 2. Test design

`make_step_features(observation)` builds a `tool`-mode step-features vector for 4 conditions —
`success`, `recoverable_failure` (`invalid_arguments`, retryable), `non_recoverable_failure`
(`division_by_zero`, not retryable), and `contradictory` (claims `last_tool_failed=False` while also
setting a retryable error type — a combination that never occurs in real gold data, used to probe
out-of-distribution robustness) — **identical in every field except the retry-state block**
(`goal_attempt_count`/`last_error_type`/`last_error_retryable`/`last_failed_operand_a`/`b`), which is
exactly and only what `RETRY_FEATURE_SLICE` reads.

For each architecture, a 3-step probe runs: a neutral WARM-UP step, the INTERVENTION step (one of the
4 conditions), and a neutral PROBE step. This separates two distinct timing questions:
- **`at_intervention`**: does `lang_hidden`/the `ambiguity` logits change AT THE SAME STEP as the
  intervention? (tests for an immediate, same-step closed loop)
- **`at_probe`**: does it change one step LATER, after a neutral step? (tests for a delayed loop, e.g.
  a shared-memory write-then-read-next-step pattern)

## 3. Results — real, architecture-distinguishing information flow, exactly as designed

| architecture | responds immediately (same step) | responds with 1-step delay |
|---|---|---|
| **A** | **No** (0/3 seeds, both random-init and after 5 epochs of real training) | **No** |
| **A+** | **No** (0/3 seeds) | **Yes** (3/3 seeds) |
| **A++** | **Yes** (3/3 seeds) | **Yes** (3/3 seeds) |
| **A+++** | **Yes** (3/3 seeds) | **Yes** (3/3 seeds) |

This is exactly the theoretically-predicted pattern given each architecture's actual code:
- **A**: `lang_out` is computed ONCE in `init_episode` from the input text alone, and is never touched
  by `step_features` again — architecturally impossible to respond, confirmed as the literal negative
  control (max difference = 0.0 across every condition pair, every seed, both random-init and trained).
- **A+**: `forward_step` reads `carry["shared_memory"]` (written by the PREVIOUS step) into `lang_in`
  BEFORE this step's `memory_writer` update runs — so an intervention's effect on `exec_hidden` this
  step cannot reach `lang_hidden` until the FOLLOWING step reads the updated memory. Confirmed: zero
  same-step sensitivity, nonzero one-step-delayed sensitivity, in every seed and after real training.
  This is precisely the "one-way-pass-masquerading-as-bidirectional" pattern Section 21 warns about —
  A+'s loop is real, but genuinely delayed, not instantaneous.
- **A++/A+++**: the explicit `failure_feedback` sub-network reads `step_features[:, RETRY_FEATURE_SLICE]`
  directly into `lang_in` at the SAME `forward_step` call — confirmed: nonzero same-step sensitivity in
  every seed, both random-init and after training (e.g. trained A++: immediate diff = 0.344,
  far above the 1e-9 threshold). They ALSO retain A+'s one-step-delayed path (they share the same
  `shared_memory` mechanism), so both timing channels are present simultaneously — a strictly richer,
  computationally distinct information pathway from both A and A+, not merely "A+ with bigger numbers".

Numeric detail (seed 17, random-init): A+ delayed diff = 0.0167, A++ immediate diff = 0.0521 / delayed
diff = 0.0350, A+++ immediate diff = 0.0526 / delayed diff = 0.0345. After 5 epochs of real
class-weighted training (seed 17): A+ delayed diff = 0.166, A++ immediate diff = 0.344 / delayed diff
= 0.091, A+++ immediate diff = 0.127 / delayed diff = 0.077 — the pattern (A silent, A+ delayed-only,
A++/A+++ both) holds identically before and after training, confirming training does not somehow
collapse the closed-loop pathway closed.

## 4. A real bug found (and fixed) while building this audit

The first draft of `run_three_step_probe` contained a stray `torch.manual_seed(SEED)` call (a leftover
with no purpose — nothing stochastic happens inside the function; the model is already fully
materialized and every input is a fixed constant). This silently reset the GLOBAL RNG to a fixed value
on every call, which corrupted `main()`'s multi-seed sweep: since 4 architectures were constructed in
sequence inside each outer `seed` loop iteration, and `run_three_step_probe` was called after each
construction, every architecture **after the first** in that inner loop ended up initializing from the
SAME post-reset RNG state regardless of which nominal `seed` the outer loop was on — confirmed by
comparing parameter-sum checksums (`Aplus`'s checksum was byte-identical across all 3 "different"
seeds before the fix, while `A`'s was not, since `A` ran first in the loop and hadn't yet been affected
by the stray reset). Fixed by (1) deleting the stray call entirely and (2) re-seeding immediately
before each architecture's construction in `main()`, so every architecture's initialization is
independently reproducible from its nominal seed rather than depending on how much of the RNG stream
earlier architectures in the loop happened to consume. This is documented here as a concrete example of
exactly the kind of silent-but-detectable error this whole continuation effort exists to catch — it was
caught by noticing the reported numbers were suspiciously identical across supposedly-different seeds,
not by a pre-existing test.

## 5. Gold-label leakage check

`RETRY_FEATURE_SLICE` is checked against every real "parse" step (the one step per episode whose gold
target is `ambiguity_status`/`missing_info`/`num_requested_outputs`) across the full real `train.jsonl`
(8450 rows). Result: **0 mismatches out of 8450** — the retry-state block is ALWAYS at its fixed,
information-free default value at parse time, because no goal has started executing yet when a message
is first parsed. This is a structural guarantee, not a statistical one: the failure-feedback path
cannot leak retry-outcome information into the ambiguity/missing-info/output-count predictions, because
there is no retry outcome yet to encode at that point in every episode. (This reuses and formalizes the
same check performed ad hoc during Priority 0's investigation.)

## 6. Scope and what remains for later priorities

This audit establishes that the closed-loop feedback mechanism moves real information through the
forward pass, with a precise, architecture-distinguishing timing signature, and rules out a specific
leakage concern. It does **not** yet establish that the model's downstream EXECUTION decisions (retry
vs. give up, which step to take next) make semantically correct USE of this information in a full
free-running rollout — that full behavioral verification, across real tool observations and multi-step
trajectories, is Priority 3's `s6_evaluator.py` / `stage6-free-running-results.md`, built next.

## 7. Test coverage added this audit

`s6_tests.py` gained 4 new tests (32/32 passing, zero `s4_tests.py`/`s5_tests.py` regression):
- `test_retry_feature_slice_always_default_at_parse_steps` (the leakage guard, now a permanent
  regression test, not just a one-off audit script finding)
- `test_architecture_a_never_responds_to_retry_state_intervention`
- `test_architecture_a_plus_responds_only_with_one_step_delay`
- `test_architecture_a_plus_plus_and_a_plus_plus_plus_respond_immediately`
