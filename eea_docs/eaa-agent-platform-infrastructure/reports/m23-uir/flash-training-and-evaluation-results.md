# NLA M11 Flash Model Development — Training & Evaluation Results (Flash vs. 300K baseline)

**Status: Completed** (for the scope actually run — see `flash-architecture-design.md` Section 6 and
`flash-consolidated-report.md` Section 4 for the full status ledger against the directive's complete
ask).

Raw data: `training/nla/m23-uir/checkpoints/flash/flash-training-summary.json`,
`flash-training-log.jsonl`, `flash-evaluation-s6_dev.json`, `flash-evaluation-s6_acceptance.json`, 4
checkpoints `flash-{FlashA,FlashAplus}-seed{17,29}.pt`. Tests: `flash_tests.py`, 7/7 passing;
`s4_tests.py` 8/8, `s5_tests.py` 15/15, `s6_tests.py` 38/38 all still passing unmodified (no regression
from adding the Flash scripts).

## 1. Training recipe (explicit, honest about the reduced budget vs. Stage 6's 12-epoch/3-seed sweep)

CPU-only (2 vCPU, 3.8 GiB RAM, no GPU — same Stage 0 hardware audit this whole program operates under).
A 1-epoch timing probe (`/tmp/flash_timing_test.log`) measured ≈33–37 s/epoch for Flash's ~1M-param
models (vs. ≈15–18 s/epoch for Stage 6's 300K models) — consistent with the ≈3.7× parameter-count
ratio. Given this, the full run used **10 epochs × 2 seeds (17, 29) × 2 architectures** (4
runs, ≈27 minutes total wall-clock), a deliberately reduced budget vs. Stage 6's 12 epochs × 3 seeds ×
4 architectures — reported honestly here rather than silently presented as a like-for-like sweep. Same
optimizer (Adam, lr=2e-3), same batch size (32), same class-weighted loss (Priority 0's
`compute_all_class_weights`, `use_class_weights=True`) as Stage 6's final (Priority 5) configuration.

## 2. Teacher-forced training curves (summary)

All 4 runs converged smoothly (train loss falling from ≈4–6 at epoch 1 to ≤0.01–0.24 by epoch 10) with
**zero training instability or divergence** — Flash's larger parameter count did not introduce
optimization difficulty at this scale/learning-rate. `action`/`tool`/`operand_a`/`operand_b`/`goal`/
`done` (the Execution Specialist's 6 heads) reached ≥0.97–1.000 teacher-forced validation accuracy in
every run, matching Stage 6's execution-side ceiling. The Language Specialist's `parsed_types`
accuracy — Stage 6's own hardest-to-learn teacher-forced head — plateaued at **0.24–0.47** across the 4
Flash runs, in the SAME range as Stage 6's 300K models (0.25–0.38 typical, occasionally ≈0.36–0.47 for
favorable seeds) — i.e. **no clear improvement from 3.7× more parameters** on this specific head, the
first signal (confirmed below at the free-running/end-to-end level) that Flash's extra capacity was not
the bottleneck Stage 6's own diagnostics predicted it might not be.

| Run | Final train loss | val `parsed_types` acc | val `ambiguity` acc | val `num_outputs` acc |
|---|---:|---:|---:|---:|
| FlashA seed17 | 0.0002 | 0.355 | 0.929 | 0.792 |
| FlashA seed29 | 0.0092 | 0.465 | 0.950 | 0.834 |
| FlashA+ seed17 | 0.0006 | 0.352 | 0.944 | 0.779 |
| FlashA+ seed29 | 0.2396 | 0.297 | 0.908 | 0.723 |

## 3. Free-running evaluation — end-to-end exact match (the real acceptance metric, never teacher-forced)

Evaluated with `flash_evaluator.py` (the architecture-agnostic fork of `s6_evaluator.py`'s
`EpisodeSimulator`/`score_episode`/`evaluate_checkpoint`) against the SAME frozen `s6_dev` (1139 rows)
and `s6_acceptance` (894 rows) splits Stage 6's 12 checkpoints were evaluated against.

| Model | Params | `s6_dev` EM | `s6_acceptance` EM |
|---|---:|---:|---:|
| FlashA seed17 | 1,134,438 | 0.428 | 0.438 |
| FlashA seed29 | 1,134,438 | 0.475 | 0.357 |
| FlashA+ seed17 | 1,143,002 | 0.426 | 0.405 |
| FlashA+ seed29 | 1,143,002 | 0.241 | 0.364 |
| **Flash mean (n=4)** | **≈1.14M** | **0.392** | **0.391** |
| 300K mean, ALL 12 Stage 6 checkpoints (A/A+/A++/A+++ × 3 seeds) | 309,378 | 0.443 | 0.431 |
| 300K mean, **A++ only** (the architecture Flash scaled up) (n=3) | 309,378 | 0.464 | 0.354 |

**Headline finding: scaling the best-developed Stage 6 architecture (A++) to ≈3.7× its parameter
count, with the data, encoding, loss function, and training recipe held fixed, did NOT improve
end-to-end exact match.** Flash's mean EM (0.392 dev / 0.391 acceptance) is flat-to-slightly-lower than
both the all-12-checkpoints 300K mean (0.443 / 0.431) and the A++-only 300K mean on `s6_dev` (0.464),
though marginally HIGHER than A++-only's `s6_acceptance` mean (0.354) — the pattern is noisy
seed-to-seed (consistent with Stage 6's own well-documented high seed variance, e.g. A++ seed17's 0.598
vs. seed43's 0.393 on `s6_dev`) rather than a clean win or loss, but there is **no evidence of the
large, consistent improvement a pure-capacity-bottleneck hypothesis would have predicted**.

## 4. Per-family breakdown — does scale help the SPECIFIC families Stage 6 identified as hardest?

Comparing Flash's 4-checkpoint mean against the 300K program's full 12-checkpoint mean on the same
`s6_dev` families, for the families Stage 6 Continuation's Priority 5 report specifically flagged:

| Family | Flash mean EM (n=4) | 300K mean EM (n=12) | Direction |
|---|---:|---:|---|
| `multi_output_pair` (Stage 6's single hardest family, 0.000 everywhere) | 0.000 | 0.000 | **Unchanged** — capacity does not touch this failure at all |
| `tool_failure_recovery_retry` (hardest family pre-Priority-5, template-shape-memorization root cause) | 0.009 | 0.146 | **Worse** with more capacity |
| `ambiguous_selection` (Priority 5 Fix #1 target) | 0.093 | 0.260 | **Worse** with more capacity |
| `four_output_request` (MAX_OUTPUTS-cap boundary family) | 0.143 | 0.048 | Better with more capacity |
| `output_count_overflow` (beyond-cap sentinel family) | 0.129 | 0.126 | Essentially unchanged |

**Interpretation.** This is the strongest evidence in this experiment for the Stage 6 Continuation's own
hypothesis (`stage6-priority5-failure-driven-iteration.md`): the dominant failure mode on
`tool_failure_recovery_retry`/`ambiguous_selection` was diagnosed as **template-shape memorization at
the `understand`/parse step** — an ENCODING / training-data-diversity problem, not a raw-capacity
problem. Giving the model 3.7× more parameters with the EXACT SAME narrow training signal did not fix
this, and on these two specific families performed **measurably worse** (plausibly because more
capacity makes it easier, not harder, to memorize the exact small set of training template shapes,
over-fitting to spurious surface features rather than the underlying semantic pattern — though this
session's 2-seed/10-epoch budget cannot rule out this being partly a training-recipe-mismatch artifact
rather than a purely architectural one; see Section 5). `multi_output_pair`'s unchanged 0.000 is
consistent with a distinct, deeper structural gap (never diagnosed to completion in Stage 6 either —
flagged as NEXT work in `STAGE6_JOURNAL.md`) that neither this scale increase nor Stage 6's own fixes
have touched. `four_output_request`'s improvement is the one family where more capacity measurably
helped, though on a small sample (35 rows/family × 4 models = 140 observations) that should be read as
suggestive, not conclusive.

## 5. Threats to the comparison's validity (explicit, honest)

- **Reduced training budget**: Flash used 10 epochs/2 seeds vs. Stage 6's 12 epochs/3 seeds (Section
  1) — a larger model might plausibly benefit from MORE epochs than a smaller one at the same
  learning rate, not fewer; this comparison cannot rule out that a longer Flash run would close some
  of the gap. This is reported as a known limitation, not papered over.
- **Per-family sample sizes are small** (35 rows/family on `s6_dev`, scored per checkpoint) — individual
  family deltas (Section 4) carry real sampling noise on top of the already-documented seed variance.
- **No learning-rate retuning for the larger model** — Flash reused Stage 6's lr=2e-3 unchanged; a
  systematically lower learning rate is a standard scaling adjustment this experiment did not explore.
- **Only 2 architectures, 2 seeds each** (4 checkpoints total) vs. Stage 6's 12 — statistically thinner
  evidence than Stage 6's own sweep; the directional finding (no clear capacity win) is consistent
  across both Flash architectures and both the `s6_dev`/`s6_acceptance` splits, which is some
  corroboration, but a session with a larger compute budget should treat this as a hypothesis to
  confirm with more seeds, not a settled conclusion.
