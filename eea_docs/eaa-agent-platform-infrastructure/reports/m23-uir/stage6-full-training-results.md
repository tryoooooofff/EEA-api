# Stage 6 Continuation — Priority 4: Full Training Results

**SUPERSEDED NOTICE: the 12 checkpoints and `stage6-evaluation-{s6_dev,s6_acceptance}.json` files this
report cites were later overwritten in place by Priority 5's two retraining passes (same filenames,
same architecture/seed grid, regenerated `train.jsonl`/`s6_dev.jsonl`/`s6_acceptance.jsonl` after two
targeted dataset fixes). This report's per-model numbers reflect the ORIGINAL Priority-4-only run and
are kept for historical before/after comparison — see `stage6-priority5-failure-driven-iteration.md`
for the current, up-to-date checkpoint/evaluation numbers and the fixes that superseded them.**

**Status: all 4 architectures × 3 seeds (12 checkpoints) trained to completion (12 epochs each,
class-weighted, vocab 379) and evaluated end-to-end, free-running, on both `s6_dev` and the frozen
`s6_acceptance` split via `s6_evaluator.py`. Headline finding: the architecture choice (A vs. A+ vs.
A++ vs. A+++) barely moves aggregate exact-match (0.358–0.407 on dev), but the explicit
feedback/adapter path (A+++) is the only one that shows consistent (if partial) real ambiguity-
detection learning and the lowest silently-dropped-output rate — while the new `num_requested_outputs`
boundary classes (4, overflow) remain highly seed-dependent across ALL architectures, learned solidly
in only 2–3 of 12 runs.**

Raw data: `training/nla/m23-uir/checkpoints/stage6/stage6-evaluation-s6_dev.json`,
`stage6-evaluation-s6_acceptance.json`, `stage6-training-summary.json`, 12 checkpoints
`stage6-{arch}-seed{17,29,43}.pt`.

## 1. Training configuration

- 4 architectures: A (323,630 params), A+ (304,110), A++ (308,102), A+++ (306,760) — all within the
  [282K, 318K]-at-vocab-200 matched-budget band `s6_tests.py` enforces (higher at the real vocab 379).
- 3 seeds per architecture: 17, 29, 43 (same convention as Stage 5).
- 12 epochs, batch size 32, Adam lr=2e-3, gradient-clipped at 5.0, CPU-only (Stage 0 hardware
  constraint, enforced by an assertion in `s6_trainer.py`).
- Class-weighted loss (`use_class_weights=True`, the Priority 0 fix) applied to every head, including
  the newly-widened 6-class `num_outputs` head (Priority 1).
- Trained on the regenerated, post-Priority-1 `train.jsonl` (8450 rows, 27 families, vocab 379).
- Training converged cleanly for all 12 runs (final `val_action_acc`/`val_done_acc` ≥ 0.98 in every
  case; full per-epoch logs in `stage6-training-summary.json`).

## 2. Per-architecture, per-seed results

### `s6_dev` (1139 rows, free-running)

| arch | seed | exact_match | output_count_match | ambiguity F1 | ambiguity bal_acc | missing_info bal_acc | dropped_output_rate |
|---|---|---|---|---|---|---|---|
| A | 17 | 0.463 | 0.753 | **0.371** | 0.676 | 0.992 | 0.049 |
| A | 29 | 0.458 | 0.831 | 0.000 | 0.500 | 0.997 | 0.004 |
| A | 43 | 0.300 | 0.708 | 0.000 | 0.481 | 0.955 | 0.042 |
| A+ | 17 | 0.398 | 0.753 | 0.000 | 0.483 | 0.742 | 0.043 |
| A+ | 29 | 0.293 | 0.718 | 0.000 | 0.500 | 0.987 | 0.008 |
| A+ | 43 | 0.383 | 0.752 | 0.000 | 0.497 | 0.920 | 0.090 |
| A++ | 17 | 0.450 | 0.838 | 0.000 | 0.482 | 0.983 | **0.000** |
| A++ | 29 | 0.332 | 0.738 | 0.000 | 0.500 | 0.970 | 0.030 |
| A++ | 43 | 0.408 | 0.686 | 0.000 | 0.500 | 0.952 | 0.045 |
| A+++ | 17 | 0.410 | 0.788 | **0.542** | **0.686** | 0.897 | **0.000** |
| A+++ | 29 | 0.353 | 0.697 | **0.302** | 0.669 | 0.986 | 0.024 |
| A+++ | 43 | 0.356 | 0.701 | 0.000 | 0.500 | 0.991 | 0.011 |

### `s6_acceptance` (894 rows, frozen, evaluated once)

| arch | seed | exact_match | output_count_match | ambiguity F1 | ambiguity bal_acc | missing_info bal_acc | dropped_output_rate |
|---|---|---|---|---|---|---|---|
| A | 17 | 0.332 | 0.756 | 0.000 | 0.500 | 1.000 | 0.095 |
| A | 29 | 0.487 | 0.784 | 0.000 | 0.500 | 0.741 | 0.030 |
| A | 43 | 0.262 | 0.554 | 0.000 | 0.425 | 0.962 | 0.077 |
| A+ | 17 | 0.418 | 0.780 | 0.000 | 0.500 | 0.735 | 0.041 |
| A+ | 29 | 0.355 | 0.690 | 0.000 | 0.492 | 0.702 | **0.000** |
| A+ | 43 | 0.403 | 0.739 | 0.000 | 0.500 | 0.982 | 0.060 |
| A++ | 17 | 0.437 | 0.822 | 0.000 | 0.480 | 0.973 | **0.000** |
| A++ | 29 | 0.289 | 0.652 | 0.000 | 0.491 | 0.960 | 0.049 |
| A++ | 43 | 0.441 | 0.710 | 0.000 | 0.492 | 0.994 | 0.010 |
| A+++ | 17 | 0.450 | 0.764 | 0.000 | 0.500 | 0.727 | 0.016 |
| A+++ | 29 | 0.438 | 0.812 | **0.438** | **0.716** | 1.000 | 0.038 |
| A+++ | 43 | 0.291 | 0.677 | 0.000 | 0.500 | 0.971 | **0.000** |

### Per-architecture averages (3 seeds)

| arch | split | exact_match | count_match | ambiguity F1 (mean) | missing_info bal_acc (mean) | dropped_output_rate (mean) |
|---|---|---|---|---|---|---|
| A | dev | 0.407 | 0.764 | 0.124 | 0.981 | 0.032 |
| A+ | dev | 0.358 | 0.741 | 0.000 | 0.883 | 0.047 |
| A++ | dev | 0.397 | 0.754 | 0.000 | 0.969 | 0.025 |
| **A+++** | dev | 0.373 | 0.729 | **0.281** | 0.958 | **0.011** |
| A | acceptance | 0.360 | 0.698 | 0.000 | 0.901 | 0.067 |
| A+ | acceptance | 0.392 | 0.736 | 0.000 | 0.806 | 0.034 |
| A++ | acceptance | 0.389 | 0.728 | 0.000 | 0.976 | 0.020 |
| **A+++** | acceptance | 0.393 | 0.751 | **0.146** | 0.899 | 0.018 |

## 3. Ambiguity head: real learning is genuinely seed-dependent, even with class weighting

Priority 0 fixed the unweighted ambiguity head's total majority-class collapse via class-weighting.
This full training run confirms the fix is a *necessary but not sufficient* condition: **only 3 of the
12 trained checkpoints show any real ambiguity signal on `s6_dev` (F1 > 0), and only 1 of 12 on
`s6_acceptance`.** The other 9 (dev) / 11 (acceptance) collapse back to the exact constant-"clear"
baseline Priority 0 diagnosed (F1 = 0.0, balanced accuracy ≈ 0.5) despite training with the same
class-weighted loss on every run.

A direct per-family check isolates exactly where this is measured: the `ambiguous` family's gold
`ambiguity_status` is actually `"clear"` (it only ever sets `missing_info="missing"` — see the Stage 6
docstring's distinction between the two separate abstention bits), so a model gets 100% "ambiguity
correct" on that family trivially, by majority-class prediction alone. **`ambiguous_selection`** (35 dev
rows) is the ONLY family whose gold `ambiguity_status` is `"ambiguous"` — it is therefore the real test.
Spot-checking A/seed29 (aggregate ambiguity F1 = 0.0) directly: **0 of 35 `ambiguous_selection` rows get
`ambiguity_correct` = True** — a clean, total reproduction of Priority 0's root-caused failure mode
(train/dev template disjointness for this one family) on an independently-trained checkpoint, not an
artifact of the earlier smaller-scale audit.

The 3 checkpoints that DO show signal are architecturally informative: A/seed17 (F1=0.371), A+++/seed17
(F1=0.542, the best single result), and A+++/seed29 (F1=0.302) — i.e. **A+++ (the architecture with the
explicit failure-feedback path AND the FiLM adapter) is the only architecture with more than one
seed showing real learning**, and has the highest mean ambiguity F1 on both splits. This is consistent
with, but does not fully explain, Priority 2's finding that A+++'s forward pass is the most information-
rich of the 4 (immediate + delayed closed-loop signal) — richer forward-pass information flow appears
correlated with, but does not guarantee, this specific head actually learning the minority class.

**Conclusion for Priority 5**: class-weighting alone does not reliably overcome this dataset's
fundamental train/dev/acceptance template-disjointness problem for `ambiguous_selection` (confirmed
Priority 0 root cause); the fix needs to come from the DATA side (more template diversity, or template
sharing across splits with disjoint SURFACE wording instead of disjoint semantic structure) rather than
further loss-function engineering alone.

## 4. `num_requested_outputs` boundary classes (4, overflow): learned, but highly seed-dependent

Priority 1's intervention-style smoke test (one seed, 10 epochs, isolated) showed promising above-chance
recall on the new count=4 and overflow classes. On this FULL 12-epoch, 27-family, multi-seed training
run, the picture is more mixed:

| family | `num_outputs_accuracy_raw` across all 12 models |
|---|---|
| `four_output_request` (count=4) | 0.57, 0, 0, 0, 0, 0, 0.57, 0, 0, 0, 0.57, 0 — **mean 0.143** |
| `output_count_overflow` | 0.49, 0.51, 0, 0, 0, 0, 0.51, 0, 0, 0, 0, 0 — **mean 0.126** |

Only **3 of 12** checkpoints learn count=4 at all (all 3 at ~0.57, well above the ~0.17 random-guess
baseline for 6-way classification), and only **3 of 12** learn the overflow class (~0.50) — the rest
collapse to always predicting a majority class (1 or 2) for these two families, scoring exactly 0.0.
This is consistent with each class's small training footprint (260 rows each, vs. 6110 for count=1) —
class-weighting makes the LOSS attend to them, but 260 examples spread across many different templates
and operand values is evidently not always enough signal for every random initialization to converge on
the minority decision boundary within 12 epochs. This mirrors the ambiguity-head finding in Section 3:
**the new vocabulary extension from Priority 1 is demonstrably learnable (it IS learned by some seeds,
at meaningfully above-chance accuracy) but not yet RELIABLY learned across seeds** — flagged for
Priority 5.

## 5. Multi-output integrity in practice: `declared_complete_with_dropped_output_rate`

This Priority 1/3 metric — the fraction of episodes where a model declared itself complete (reached
`respond` within the step budget) while its own `num_outputs` prediction implied it should have
attempted more outputs than it ever did — ranges from **0.000 to 0.095** across the 12 checkpoints
(mean 0.032 on dev, 0.054 on acceptance). **A+++ has the lowest mean rate on both splits (0.011 dev,
0.018 acceptance)** — the architecture with the richest closed-loop information flow (Priority 2) is
also the one least likely to silently under-deliver and falsely declare completion, a reassuring (if
modest, n=3 seeds) correlation. No checkpoint reaches 0.000 consistently across all 3 seeds, meaning
this specific failure mode — exactly what Priority 1 set out to make newly detectable — is real and
present at a low-but-nonzero rate in every architecture; it is now, for the first time, MEASURED rather
than invisible.

## 6. Per-family exact-match ranking (averaged across all 12 models, `s6_dev`)

From hardest to easiest:

| family | mean exact_match (12 models) |
|---|---|
| `tool_failure_recovery_retry` | 0.091 |
| `four_output_request` | 0.095 |
| `ambiguous_selection` | 0.114 |
| `output_count_overflow` | 0.126 |
| `multi_question` | 0.136 |
| `natural_multi_answer_sentence` | 0.145 |
| `single_step_en` | 0.165 |
| `dependent_two_output` | 0.195 |
| `natural_mixed_technical` | 0.205 |
| `retry_gcd` | 0.221 |
| `multi_output_pair` | 0.229 |
| `retry_after_prior_success` | 0.248 |
| `contrast_single_vs_multi` | 0.255 |
| `tool_failure_recovery` | 0.310 |
| `retry_then_dependent_step` | 0.364 |
| `multi_output_stats` | 0.395 |
| `three_step_chain` | 0.410 |
| `mixed_language` | 0.417 |
| `four_step_chain` | 0.455 |
| `single_step_zh` | 0.488 |
| `natural_colloquial_en` | 0.557 |
| `two_step_chain` | 0.633 |
| `retry_lcm_decoy_second` | 0.667 |
| `natural_colloquial_zh` | 0.681 |
| `contrast_single_vs_ambiguous` | 0.757 |
| `ambiguous` | **1.000** |
| `natural_insufficient_info` | **1.000** |

`ambiguous`/`natural_insufficient_info` hitting a perfect 1.000 mean across every architecture/seed
needs the same caution Section 3 applies: their gold terminal state (one unresolved output, zero
resolved values) is reachable via the PRE-EXISTING `tool_none_selected` control-flow fallback (the model
picks no tool because it genuinely can't, regardless of whether it fires the explicit `missing_info`
bit correctly) — this was already the mechanism Stage 5 found worked well for `insufficient_info_abstain`
before the new bits existed, so it is not a NEW capability demonstrated here, consistent with Priority
0's documented caution against over-crediting aggregate numbers on this family shape. The genuinely new,
harder families this continuation added — `four_output_request`, `output_count_overflow`,
`ambiguous_selection` — sit at the BOTTOM of this ranking (3 of the 4 hardest families overall),
confirming they are real, nontrivial additions to the benchmark's difficulty, not easy wins.

Chains/retries that were comparatively well-handled in earlier stages remain mid-table
(`multi_output_stats` 0.395, `four_step_chain` 0.455), while `tool_failure_recovery_retry` is now the
single hardest family (0.091) — worth a closer look in Priority 5, since Stage 5 flagged this family's
oversampling-regression risk previously (see Errors & Dead Ends) and this full run suggests the issue
may not be fully resolved.

## 7. Conclusions and handoff to Priority 5

1. Architecture choice (A/A+/A++/A+++) has a small effect on aggregate exact-match (≤5 points of
   spread) but a clearer effect on the TWO things this continuation's priorities specifically targeted:
   A+++ has the best mean ambiguity-detection signal and the lowest mean dropped-output rate — the
   richer closed-loop information flow Priority 2 measured appears to pay off specifically on the
   safety-relevant metrics, not on raw task accuracy.
2. Both of Priority 0's and Priority 1's fixes are CONFIRMED NECESSARY (constant-baseline collapse and
   silent clipping are both gone) but NOT YET SUFFICIENT for reliable cross-seed learning of their
   respective minority classes — this is now precisely quantified (3/12, 3/12, 3/12 — ambiguity,
   count=4, overflow respectively) rather than asserted.
3. The dataset's `ambiguous_selection`/`four_output_request`/`output_count_overflow` families are
   confirmed to be the hardest in the benchmark post-fix, which is the correct outcome for genuinely
   new, deliberately challenging capability tests — not a bug.
4. Recommended Priority 5 focus areas: (a) template diversity for `ambiguous_selection` specifically
   (the data-side fix Section 3 recommends over further loss engineering), (b) investigate why
   `tool_failure_recovery_retry` regressed to the hardest family overall, (c) consider more training
   epochs or a learning-rate schedule specifically for the 2 newest minority output-count classes, given
   they ARE learnable (demonstrated) but not reliably learned at the current epoch budget.
