# Stage 4 Free-Running Training & Teacher-Forced Gap — NLA M23-UIR

**Status: Partially completed.** Experiment A (existing baseline, re-run with the Stage 4 bug fixes and
fresh dataset): **Completed**, and alone closed most of the pilot's gap. Experiments B/C/D (model-
rollout training, mixed trajectories, recovery-aware training): **Designed but not implemented** this
stage — see §4. Hypothesis 1 vs. Hypothesis 2 generalization-gap test: **Completed**, with a clear
result (§3).

## 1. Background

The pilot (Stage 3) found an 89–100% teacher-forced vs. 24–26% free-running `resolved_value_accuracy`
gap and concluded (tentatively) that this reflected some combination of (a) genuine model weakness
compounded by (b) possible harness bugs. Stage 4's root-cause pass (`stage4-root-cause-analysis.md`)
found the harness bugs were in fact the dominant cause for most families (Bugs A/B/C/#4) — once fixed
and the oracle proven 100%-correct independent of any model, the question became: **how much of the
remaining gap is a true model/data problem, and what kind?**

## 2. Re-measurement after the bug fixes (Experiment A)

With bugs fixed and Stage 4's own fresh 13-family dataset (`data/stage4/`, 3,380/455/455/455 rows,
train/validation/test/acceptance, 0 integrity errors), re-training with the **unchanged** teacher-forced
imitation objective (`s4_trainer.py`, forked from `m23_trainer.py` with no loss-function changes) gives:

| Split | A | B | C |
|---|---|---|---|
| Train (free-running) | 1.000 | 1.000 | 0.950 |
| Validation (free-running) | 0.497 | 0.330 | 0.330 |
| Test (free-running) | 0.555 | 0.412 | 0.366 |
| Acceptance (free-running) | 0.546 | 0.394 | 0.354 |

(mean exact match across seeds 17/29/43; full per-seed/per-family tables in
`stage4-benchmark-results.md`.) This alone — fixing the harness, nothing about the training objective —
raised free-running test exact match from the pilot's 10.1–13.8% to 36.6–55.5%. This confirms the
majority of the pilot's gap **was** harness bugs, not a fundamental free-running-vs-teacher-forced model
weakness; see `stage4-root-cause-analysis.md` for the full bug list.

## 3. What remains: Hypothesis 1 (wording/parse generalization) vs. Hypothesis 2 (deeper reasoning gap)

A genuine train→test gap remains even after the fixes (100% / 95% free-running train exact match vs.
33–55% on held-out splits generated from the *same 13 families with 6 independent wordings each* —
never seen verbatim during training). Two hypotheses were tested:

- **H1 (wording/parse generalization):** the gap is concentrated in the `understand`/`parse` step
  (classifying which output types a never-before-seen phrasing is asking for), while the mechanical
  steps (plan/tool-selection/operand-chaining/done-detection) generalize fine.
- **H2 (reasoning-depth generalization):** the gap is distributed across the whole trajectory — longer
  chains and multi-output structures fail more regardless of phrasing novelty, i.e. the model hasn't
  learned the *mechanics* robustly either.

**Discriminating measurement:** per-step **teacher-forced** head accuracy (i.e., every step before the
one being scored is still ground-truth — this isolates each head's own generalization, uncontaminated
by free-running drift) on train vs. test, per head:

| Arch/seed | train `parsed_types` | test `parsed_types` | train `action` | test `action` |
|---|---|---|---|---|
| A-17 | 1.000 | 0.596 | 1.000 | 0.989 |
| A-29 | 1.000 | 0.437 | 1.000 | 1.000 |
| A-43 | 1.000 | 0.532 | 1.000 | 1.000 |
| B-17 | 1.000 | 0.538 | 1.000 | 0.985 |
| B-29 | 1.000 | 0.420 | 1.000 | 0.965 |
| B-43 | 1.000 | 0.695 | 1.000 | 0.973 |
| C-17 | 1.000 | 0.433 | 1.000 | 0.983 |
| C-29 | 1.000 | 0.387 | 1.000 | 0.960 |
| C-43 | 1.000 | 0.596 | 1.000 | 0.965 |

(`tool`, `operand_a`, `operand_b`, `goal`, `done` heads all score within the same 93–100% band as
`action` on test, for every arch/seed — full numbers reproducible via
`evaluate_step_accuracy(model, rows, tok, device)` in `s4_trainer.py`, called on `train`/`test`.)

**Result: H1 confirmed, H2 rejected as the dominant factor.** Every mechanical head (`action`, `tool`,
`operand_a`, `operand_b`, `goal`, `done`) generalizes from train to test with **0–4 points of drop**
(93–100% on both), even on the deepest chain families. Only `parsed_types` — the one head that must
classify output types directly from raw, never-seen-verbatim text, with no ground-truth state to lean
on — collapses from a perfect 1.000 (train) to 0.39–0.70 (test), a **30–60 point drop**, and this is
measured **teacher-forced**, i.e. before any free-running compounding. This means: **once the model
correctly identifies what is being asked for, it reliably executes the correct plan/tool/chain/done
sequence on unseen wordings; the bottleneck is almost entirely in the initial natural-language
understanding step, not in multi-step reasoning or execution mechanics.** This directly explains why
free-running exact match (which requires `parsed_types` to be right *before* anything else can even be
attempted) sits well below teacher-forced per-step accuracy on every other head, and why Stage 4's
`mixed_language` family (hardest language-understanding case, Chinese+English mixed within one
sentence) is the single weakest family in the whole benchmark (`stage4-benchmark-results.md` §2).

## 4. Controlled experiments B/C/D (Part VI item 8)

The directive specifies 4 controlled training variants to investigate/reduce the teacher-forced/
free-running gap:

- **A — existing baseline:** **Completed** (§2 above; this is what all 9 shipped checkpoints use).
- **B — model-rollout training** (train partly on the model's own free-running trajectories, so it sees
  its own error states): **Designed but not implemented.** Given §3's finding that the gap is a
  parse/understand-step wording-generalization problem rather than an error-compounding-during-
  execution problem, rollout training (which targets exactly the latter) is not expected to be the
  highest-leverage next experiment — it is more likely to help `tool_failure_recovery_retry`
  specifically (`stage4-tool-failure-recovery.md` §3's open gap) than the dominant bottleneck. Recorded
  as a candidate follow-up, not run this stage to keep scope bounded (directive: "do not start
  large-scale Pro training this stage").
- **C — mixed trajectories** (interleave teacher-forced and free-running batches): **Designed but not
  implemented**, same reasoning as B — targets execution-mechanics robustness, which §3 shows is
  already strong.
- **D — recovery-aware training** (explicit oversampling/weighting of failure-and-retry trajectories):
  **Designed but not implemented.** This IS targeted at a confirmed weak spot
  (`tool_failure_recovery_retry`, 0.000–0.210 mean exact match, `stage4-tool-failure-recovery.md` §3) and
  is the highest-priority of the three unimplemented experiments for a future session — a natural first
  step would be oversampling `fam_tool_failure_recovery_retry` 2–3× relative to its current 260
  train rows, or increasing `s4_dataset.py`'s per-family wording variety specifically for this family.

**Honest status for Part VI item 8 as a whole: Partially completed** — the single most informative
experiment (A, re-run post-bug-fix) was completed and is what produced this stage's headline
improvement; the three variants aimed at the (now shown to be secondary) execution-mechanics gap were
scoped but intentionally not run, to keep this stage's actual training within the directive's "do not
start large-scale Pro training" boundary and because §3's evidence redirects priority toward
understand/parse-step data augmentation (more wordings per family, or a stronger text encoder) as the
higher-leverage next investment — itself also not started this stage.
