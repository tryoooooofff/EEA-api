# Stage 6 Continuation — Priority 3: Free-Running Evaluator (`s6_evaluator.py`)

**Status: `s6_evaluator.py` and `s6_deterministic_baseline.py` built, both fully tested. The
deterministic oracle reproduces the gold trajectory EXACTLY (100% `exact_match`) on every family, on
every Stage 6 split — the infrastructure (harness, scoring, and Priority 1's `num_outputs`-driven
goal-count fix) is proven internally self-consistent, independent of any trained model's quality. A
real design bug was found and fixed while building this evaluator (Section 3).**

Code: `training/nla/m23-uir/scripts/s6_evaluator.py` (free-running harness + scorer),
`s6_deterministic_baseline.py` (oracle). 4 new tests in `s6_tests.py` (36/36 passing).

## 1. What this evaluator does, and why it's not just `s5_evaluator.py` with new imports

`s6_evaluator.py` forks `s5_evaluator.py` (keeping Stage 4/5's BUG B/C chain-continuation and
failure-path fixes, and Part IV's per-goal retry-state tracking, completely unchanged) and adds:

1. **Free-running decoding of the 3 new Language Intelligence heads** (`ambiguity`/`missing_info`/
   `num_outputs`), recorded once at the "understand" step — the same convention `parsed_types` already
   uses. `score_episode` compares these against the row's own gold parse-step labels using the SAME
   `s6_metrics.py` confusion-matrix machinery Priority 0 established, so a free-running accuracy number
   is reported as a full binary/multiclass report (balanced accuracy, F1, PR-AUC, per-class
   precision/recall), never a single number trusted on its own.
2. **Multi-output integrity scoring** (Priority 1): `score_episode` reports `missing_output_count` and
   `extra_output_count` SEPARATELY (never folded into one "count mismatch" bit — under-production is
   the dangerous silent-drop direction, over-production is a different failure mode), plus a dedicated
   `declared_complete_with_dropped_output` flag: a trajectory that reached `respond` (i.e. did not hit
   the step budget) while the model's OWN `num_outputs` prediction implied more outputs than it ever
   attempted is flagged as exactly the "silently declare success while quietly doing less" failure mode
   Priority 1 exists to catch — except when the model correctly predicted the OVERFLOW sentinel, whose
   gold design is to attempt zero outputs on purpose (see Section 3).
3. **Per-family, per-architecture, per-seed reporting**: `evaluate_checkpoint` returns a full per-family
   breakdown (not just a global aggregate), and `main()` sweeps every requested architecture × seed
   combination into one JSON report.

## 2. The control loop does NOT hardcode abstention logic

A design principle carried over from Stage 4/5 and made explicit here: the harness never special-cases
"this looks like an ambiguous/overflow family, so skip goal execution." The control loop is driven
entirely by the model's OWN predicted actions (`done` vs. `select_goal` at the plan step) and its OWN
decoded `num_outputs`/`parsed_types`. If a model has not actually learned to recognize an
unsupported-count or ambiguous request, the harness will faithfully let it attempt (and fail at) goals
it shouldn't have attempted — this is what makes the evaluator an honest measurement of what the model
learned, not a scripted workaround that would hide the model's actual behavior.

## 3. A real design bug found and fixed while building this evaluator

The initial draft derived the number of goals to attempt purely from counting non-`"none"` entries in
the decoded `parsed_types` head. This is correct for every family EXCEPT
`fam_output_count_overflow` (Priority 1): that family's gold `parsed_output_types` field still stores 4
real type names (the dataset generator records the first `MAX_OUTPUTS` of the 5 types actually
mentioned, per `s6_dataset.parse_step`'s own documented behavior), **even though zero `add_output()`
calls were ever made** — the gold `state.requested_outputs` list is empty, and the correct behavior is
to decline the entire request. A harness that derives goal count from non-`"none"` `parsed_types`
entries alone would therefore make a *perfectly-trained* model attempt 4 goals for this family
regardless of how correctly it classified the request as overflow — structurally unable to ever
reproduce the gold "decline everything" trajectory, no matter how good the model is.

**Fix**: goal count is now derived from the explicit `num_outputs` head as the count AUTHORITY — exactly
the role Part VIII item 8 / Section 23 designed `num_requested_outputs` to play ("an explicit count
target... instead of only the indirect one implied by predicting N non-none slots correctly"). OVERFLOW
→ zero goals attempted; any other value N → the first N predicted types. For every other family, a
correctly-trained model's `num_outputs` and its count of non-`"none"` `parsed_types` agree by
construction, so this changes nothing in the non-overflow case — confirmed by the oracle test below
passing on every family, not just the overflow one.

This was caught by exactly the right process: before trusting the evaluator's output, a deterministic
oracle test was built specifically to prove the harness's own internal consistency, and that oracle
immediately failed on `fam_output_count_overflow` under the original (parsed-types-counting) design,
revealing the bug before any neural-model result could have been (mis)attributed to it.

## 4. Deterministic oracle baseline — proof of harness/scoring self-consistency

`s6_deterministic_baseline.py`'s `OracleEpisodeSimulator` replays each row's own gold trajectory
directly (asserting the harness's requested step mode matches the gold sequence at every step, never
running a neural forward pass), setting `decoded_ambiguity`/`decoded_missing_info`/`decoded_num_outputs`
from the gold parse-step's own fields rather than from a model. Results, run on the regenerated,
post-Priority-1 data:

| split | rows | exact_match |
|---|---|---|
| train (50/family sample) | 1350 | **1350/1350 = 1.0000** |
| s6_dev (full) | 1139 | **1139/1139 = 1.0000** |
| s6_acceptance (full) | 894 | **894/894 = 1.0000** |

Every one of the 27 families passes at 100%, including `output_count_overflow` and
`four_output_request` (the two new Priority 1 families) and every Stage-5-inherited family. This proves
the harness, the scorer, and the Priority 1 goal-count fix are mutually self-consistent with the
dataset exactly as generated — independent of whether any neural model has learned anything, the same
"infrastructure vs. learned behavior" diagnostic Stage 4/5 established (Part II item 4).

## 5. Smoke-tested against a real (lightly-trained) model

A 3-epoch smoke-training run (Architectures A and A+, seed 17, not saved/committed — scratch validation
only) was evaluated end-to-end through `s6_evaluator.py` on the full `s6_dev` split (1139 rows, ~6-12s
per architecture on CPU) to confirm the evaluator runs cleanly at realistic scale and surfaces sensible,
differentiated per-family numbers (e.g. `output_count_overflow`'s `output_count_match_rate` tracked its
`num_outputs_accuracy_raw` exactly after the Section 3 fix, confirming the two are now correctly linked;
`four_step_chain` showed several `declared_complete_with_dropped_output` episodes on the undertrained
model, exactly the failure mode this metric is designed to catch). This was a correctness smoke test,
not a real training run — Priority 4 will do full multi-seed, multi-architecture training and the real
evaluation this evaluator is built to support.

## 6. Test coverage added this audit

`s6_tests.py` gained 4 new tests (36/36 passing, zero `s4_tests.py`/`s5_tests.py` regression):
- `test_oracle_simulator_exact_match_every_family_every_stage6_split`
- `test_oracle_output_count_overflow_family_attempts_zero_goals` (directly exercises the Section 3 fix)
- `test_score_episode_detects_missing_and_extra_outputs`
- `test_score_episode_overflow_prediction_never_flagged_as_dropped_output`

## 7. Scope for later priorities

This report covers the evaluator's correctness and internal consistency. Full free-running results on
a REAL, fully-trained model (across all 4 architectures × multiple seeds, with the ambiguity/
missing-info/num-outputs reports Priority 0/1 established) are Priority 4's deliverable, using this
evaluator as the measurement tool.
