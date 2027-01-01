# Stage 6 Continuation — Priority 0: Ambiguity Evaluation Metric Audit

**Status: concern CONFIRMED for `ambiguity_status`, partially fixed; `missing_info` and `num_outputs`
were NOT affected by the same failure mode. Code fix (class-weighted loss) implemented and verified;
residual limitation (dataset template diversity) identified and documented for Priority 4/5.**

Reproducible artifact: `training/nla/m23-uir/scripts/s6_ambiguity_audit.py`, raw numbers at
`training/nla/m23-uir/checkpoints/stage6/ambiguity-audit-results.json`. Metrics implementation:
`training/nla/m23-uir/scripts/s6_metrics.py` (unit-tested, 5 new tests in `s6_tests.py`).

## 1. Exact counts (no sampling, no estimation)

Computed directly from every `action == "parse"` step in each split (one per episode):

| split | total parse steps | `ambiguity_status` | prevalence (ambiguous) | `missing_info` | prevalence (missing) | `num_requested_outputs` |
|---|---|---|---|---|---|---|
| train | 7930 | clear=7670, ambiguous=260 | 3.28% | complete=7150, missing=780 | 9.84% | {1: 6110, 2: 1560, 3: 260} |
| s6_dev | 1069 | clear=1034, ambiguous=35 | 3.27% | complete=964, missing=105 | 9.82% | {1: 824, 2: 210, 3: 35} |
| s6_acceptance | 824 | clear=789, ambiguous=35 | 4.25% | complete=754, missing=70 | 8.50% | {1: 614, 2: 175, 3: 35} |

This confirms the user's flagged concern's arithmetic exactly: s6_dev has 35/1069 ambiguous rows
(3.27% prevalence), and an always-"clear" constant predictor on this split scores **96.73% raw
accuracy** — statistically indistinguishable from the previously reported "~0.967" smoke-train figure.

## 2. Literal constant-predictor baseline (s6_dev)

A predictor that is never shown the input and always outputs the majority class:

| field | constant prediction | raw accuracy | balanced accuracy | F1 (positive class) | recall (positive class) |
|---|---|---|---|---|---|
| `ambiguity_status` | always "clear" | 0.9673 | 0.5000 | 0.0000 | 0.0000 |
| `missing_info` | always "complete" | 0.9018 | 0.5000 | 0.0000 | 0.0000 |

Raw accuracy on an imbalanced binary target is **not evidence of learning by itself** — a constant
predictor scores 0.9673 on `ambiguity_status` by construction, and balanced accuracy / F1 are exactly
0.5 / 0.0 respectively, which is the correct, uninflated score for "ignores the input entirely."

## 3. Was the previously reported "~0.967 ambiguity accuracy" real signal?

**No — for the unweighted model, it was not.** A real Architecture A model was trained for 8 epochs
on the real `train.jsonl` (7930 rows) with the Stage 6 Part III/IV trainer's original (unweighted)
cross-entropy loss, then evaluated on `s6_dev` with the full audit metric suite. Its confusion matrix
at epoch 8:

```
tp=0  fp=0
fn=35 tn=1034
```

This is **bit-for-bit identical** to the literal constant-"clear" baseline's confusion matrix. Raw
accuracy = 0.9673 (matches the baseline exactly), balanced accuracy = 0.5000, F1 = 0.0000, recall =
0.0000, predicted-positive rate = 0.0000. `beats_constant_baseline_on_f1` = **False**.
`beats_constant_baseline_on_balanced_accuracy` = **False**. The journal/PR commit-message claim that
this "confirms real learnable signal" was **incorrect** and is retracted; the model had in fact
collapsed to the majority class, exactly as the user's flagged concern predicted. Root cause: plain
unweighted `F.cross_entropy` over a ~30:1 negative:positive ratio has essentially no gradient
incentive to ever predict the minority class, since misclassifying all 260/7930 (3.3%) positive
training rows costs almost nothing relative to the total loss.

**`missing_info` and `num_requested_outputs` did NOT suffer this failure mode.** The same unweighted
8-epoch run's confusion matrix for `missing_info` is `tp=98, fp=20, fn=7, tn=944` — precision=0.831,
recall=0.933, F1=0.879, balanced accuracy=0.956, PR-AUC=0.985, all clearly **above** that field's own
constant-baseline (F1=0.0, balanced accuracy=0.5). `num_requested_outputs` (multi-class, not binary)
also shows genuine above-trivial-baseline per-class performance even unweighted (class 2: F1=0.534,
class 3: F1=0.480 against a majority class that is only 77% of the data, not 97%). The user's
originally flagged number specifically named "ambiguity accuracy," and the audit confirms the concern
applies precisely to that one head, not the other two new targets, which is consistent with
`ambiguity_status` being by far the most imbalanced of the three (3.3% vs. 9.8%/multi-class ~23%
minority mass).

## 4. Correction implemented: class-weighted loss

`s6_trainer.py` now computes inverse-frequency ("balanced") class weights from the **train split
only** (`compute_all_class_weights`, built on `compute_class_weights_for_head`) and passes them into
`compute_losses_raw`'s/`compute_loss`'s `class_weights=` argument, which forwards to
`F.cross_entropy(..., weight=...)` for the 3 new heads only — the 6 original execution-decision heads
and `parsed_types`/`parsed_types_verify` are completely unaffected (verified by
`test_compute_losses_raw_accepts_class_weights_and_changes_loss_value`, which asserts the untouched
heads' loss values are numerically identical with and without `class_weights`).
`train_one_architecture` now applies this by default (`use_class_weights=True`); the previous
unweighted behavior remains available via `use_class_weights=False` for explicit A/B comparison, which
is exactly how Section 3 of this audit was produced.

Weights actually computed from the real train split (seed 17):
```
ambiguity:     [clear=0.517, ambiguous=15.25]
missing_info:  [complete=0.555, missing=5.083]
num_outputs:   [n=0 -> 1.0, n=1 -> 0.26, n=2 -> 1.017, n=3 -> 6.1, n=4 -> 1.0]
```
(classes with zero train occurrences — `num_outputs` 0 and 4 — get the defensive fallback weight 1.0;
`num_requested_outputs` is confirmed to never reach 4 in this dataset, which is exactly Priority 1's
concern, audited separately in `stage6-multi-output-integrity.md`.)

Re-running the identical 8-epoch protocol WITH class weighting:

| metric | unweighted | class-weighted |
|---|---|---|
| raw accuracy | 0.9673 | 0.9794 |
| balanced accuracy | 0.5000 | **0.6857** |
| F1 (positive) | 0.0000 | **0.5417** |
| precision | 0.0000 | 1.0000 |
| recall | 0.0000 | **0.3714** |
| PR-AUC | 0.4077 | 0.3972 |
| predicted-positive rate | 0.0000 | 0.0122 |
| beats constant baseline (F1) | **False** | **True** |
| beats constant baseline (balanced acc) | **False** | **True** |

Class weighting took the model from "provably identical to the constant baseline" to "genuinely,
measurably better than the constant baseline on every class-sensitive metric" — it now correctly
flags 13/35 ambiguous dev rows with zero false positives (precision 1.0), where it previously flagged
zero. This is a real, if partial, improvement.

## 5. Why recall plateaus at ~0.37 (and what that does — and doesn't — mean)

Extending training to 20 epochs with class weighting produces **no further improvement**
(balanced accuracy/F1/recall identical at epochs 4, 8, 12, 16, 20) — this is a genuine plateau, not an
undertrained model. Investigating why: `ambiguity_status="ambiguous"` is produced by exactly ONE
family, `ambiguous_selection`, and that family's generator deliberately uses **disjoint phrasing
templates between train and dev**:

- train templates: *"Here are three numbers: N, N, N. Work something out for me."* and *"I've got N,
  N and N here -- combine two of them somehow."* (2 templates, 260 rows)
- s6_dev templates: *"N, N, N -- process these for me, your call how."* and *"Do something with N and
  N, whichever makes sense to you."* (2 **different** templates, 35 rows)

So the model must generalize the abstract notion of "a vague, non-specific instruction" from only 2
lexical exemplars at train time to 2 entirely unseen phrasings at dev time — a genuine
generalization test, not a memorization task, and a much harder problem than `missing_info`'s signal
(which is produced by 2 different families — `ambiguous` and `natural_insufficient_info` — giving it
inherently more lexical diversity during training). The 37% recall plateau is consistent with "the
model learned a real, partial abstraction of ambiguous phrasing and generalizes to some but not all of
the two held-out dev templates," not with "the loss function is still broken." Precision staying at
1.0 throughout (zero false positives) supports this: the model is conservative, never over-firing on
clear instructions, but under-firing on one of the two unseen ambiguous templates.

**This is an honest, incomplete result, not a success claim.** Class weighting fixed the
complete-collapse failure mode the user flagged, but did not produce a high-recall ambiguity detector.

## 6. Recommendations for Priority 4 (full training) and beyond

1. **Adopt class-weighted loss as the default for all 4 architectures' Priority 4 training runs**
   (already wired as `train_one_architecture`'s default; no further code change needed).
2. **Never report raw accuracy alone for `ambiguity_status` (or any head with <10% positive
   prevalence) in any Stage 6 training-results report.** Always report balanced accuracy, F1, and the
   constant-baseline comparison alongside it — `evaluate_step_accuracy(..., detailed=True)` now
   produces exactly this via `s6_metrics.full_binary_report`.
3. **If higher ambiguity recall is required**, the evidence above points to a **dataset diversity
   fix** (more distinct `ambiguous_selection` phrasing templates in train, not just more rows of the
   same 2 templates) as the more promising next lever than further loss-function tuning — this is
   flagged for a future failure-driven iteration (Priority 5) if Priority 4's full training run still
   shows unacceptably low ambiguity recall at convergence.
4. **PR-AUC did not improve with class weighting (0.408 → 0.397, within noise)** — class weighting
   changes the decision threshold's operating point (via the loss gradient), not the underlying
   ranking quality of the model's scores, which is exactly what PR-AUC measures and exactly why both
   metrics are reported here rather than either alone.

## 7. Mask / class-weighting verification

`compute_losses_raw`'s `parse_mask`/`parse_valid` restriction (every one of the 3 new heads is scored
**only** at the one true `action=="parse"` step per episode, reusing the exact same mask the Stage 5
root-cause fix established for `parsed_types`) was re-verified unchanged by this audit — `s6_tests.py`'s
pre-existing `test_compute_losses_raw_includes_new_targets_and_is_finite` and the new
`test_compute_losses_raw_accepts_class_weights_and_changes_loss_value` both pass, the latter
additionally confirming that `class_weights` only changes the 3 new heads' loss values and leaves
every other head numerically byte-for-byte identical.

## 8. Test coverage added this audit

`s6_tests.py` gained 5 new tests (28/28 passing total, plus `s4_tests.py` 8/8 and `s5_tests.py` 15/15
unaffected — zero regression):
- `test_compute_all_class_weights_matches_manual_inverse_frequency`
- `test_compute_losses_raw_accepts_class_weights_and_changes_loss_value`
- `test_evaluate_step_accuracy_detailed_report_matches_schema`
- `test_full_binary_report_detects_constant_baseline_and_a_learning_model` (synthetic ground truth:
  asserts a constant classifier scores exactly balanced_accuracy=0.5/F1=0.0 despite >95% raw accuracy,
  and a correctly-separating classifier scores strictly higher on both)
- `test_pr_auc_from_scores_perfect_vs_random_ordering`
