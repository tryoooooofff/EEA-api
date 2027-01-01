# Stage 5 Part I/VI — 13-Family Frozen Acceptance Report

**Evaluated exactly once**, after full hyperparameter/architecture freeze (20-epoch, 3-seed final
training run), against `data/stage5/s5_acceptance.jsonl` (649 rows, 13 families, template-disjoint from
`train`/`s5_dev`, hash-locked by `s5_tests.py::test_s5_acceptance_hash_lock`). Per Part I item 2, this
split is never used again for tuning after this report — any further iteration must go back to
`s5_dev`.

## 0. Oracle sanity check (Gate Criterion 6)

The deterministic oracle (`s5_deterministic_baseline.py`) scores **649/649 = 100% exact match on every
one of the 13 families** on this exact split (and 5,330/5,330 on `train`, 719/719 on `s5_dev`) —
confirmed this stage and re-asserted by `s5_tests.py::test_oracle_simulator_exact_match_every_family_every_stage5_split`.
Any imperfection reported below is therefore attributable to the trained models, not to an
infrastructure/control-loop defect.

## 1. Full per-family, per-architecture, per-seed exact match (seed order: 17, 29, 43)

| family | A | A+ | B+ | C+ |
|---|---|---|---|---|
| `ambiguous` | 1.000 / 0.514 / 0.486 | 1.000 / 1.000 / 0.486 | 1.000 / 0.514 / 0.486 | **1.000 / 1.000 / 1.000** |
| `dependent_two_output` | 0.000 / 1.000 / 0.000 | 1.000 / 0.000 / 1.000 | 0.000 / 0.457 / 0.000 | 0.000 / 1.000 / 0.000 |
| `four_step_chain` | 0.543 / 0.000 / 0.086 | **1.000 / 0.486 / 1.000** | 0.000 / 0.000 / 0.000 | 0.000 / 0.486 / 0.000 |
| `mixed_language` | 0.314 / 0.000 / 1.000 | 0.000 / 0.000 / 0.000 | **1.000 / 0.686 / 1.000** | 0.314 / 0.000 / 1.000 |
| `multi_output_pair` | 0.543 / 0.543 / 0.000 | 0.000 / 0.000 / 0.543 | 0.000 / 0.000 / 0.543 | 0.000 / 0.543 / 0.000 |
| `multi_output_stats` | 0.000 / 0.000 / 0.514 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 1.000 |
| `multi_question` | 0.000 / 1.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 1.000 / 0.000 |
| `single_step_en` | 0.398 / 0.398 / 0.386 | 0.307 / 0.523 / 0.614 | 0.261 / 0.511 / 0.466 | 0.386 / 0.534 / 0.352 |
| `single_step_zh` | 0.307 / 1.000 / 0.352 | 0.341 / 0.398 / 0.773 | 0.284 / 0.636 / 0.261 | 0.352 / 0.636 / 0.625 |
| `three_step_chain` | 1.000 / 0.629 / 0.000 | **1.000 / 1.000 / 1.000** | 0.514 / 0.514 / 0.086 | 0.657 / 0.514 / 0.514 |
| `tool_failure_recovery` | 0.486 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| `tool_failure_recovery_retry` | 1.000 / 0.455 / 0.580 | 1.000 / 1.000 / 0.545 | 1.000 / 0.455 / 0.489 | 0.034 / 0.455 / 0.068 |
| `two_step_chain` | 1.000 / 0.371 / 0.629 | 0.629 / 1.000 / 0.629 | 0.000 / 0.000 / 0.000 | 0.000 / 0.371 / 0.000 |

## 2. Zero-family-elimination assessment (Gate Criterion 3)

Criterion 3 requires **all 13 families** to achieve **solid, non-zero** free-running EM. Checking which
families are non-zero on **every one of the 3 seeds, for at least one architecture**:

- **Reliably non-zero (some architecture, all 3 seeds):** `ambiguous` (C+: 1.0/1.0/1.0),
  `three_step_chain` (A+: 1.0/1.0/1.0), `single_step_en` (all 4 architectures, all seeds — lowest
  0.261), `single_step_zh` (all 4 architectures, all seeds — lowest 0.261),
  `tool_failure_recovery_retry` (A, A+, B+ all 3 seeds ≥0.455 — C+ is the exception at 0.034/0.455/0.068).
- **Not reliably non-zero for ANY architecture across all 3 seeds:** `dependent_two_output`,
  `four_step_chain`, `mixed_language`, `multi_output_pair`, `multi_output_stats`, `multi_question`,
  `tool_failure_recovery`, `two_step_chain` — every architecture hits an exact **0.000** on at least one
  seed for each of these 8 families.

**Honest verdict: Gate Criterion 3 is NOT MET.** 5 of 13 families are solidly non-zero for at least one
architecture across all seeds (and the `tool_failure_recovery_retry` fix specifically succeeded for 3
of 4 architectures — a major improvement over Stage 4's 0.000–0.210 ceiling, see
`stage5-retry-and-regression-fixes.md`). But 8 of 13 families, including several that were *not*
previously flagged as problem families in Stage 4 (`multi_output_pair`, `multi_output_stats`,
`multi_question`, `mixed_language`), still hit exact zero on at least one seed for every architecture
tested. No architecture — including A+, A's best alternative — achieves non-zero on all 13 families
simultaneously on any single seed.

## 3. A newly surfaced regression: `tool_failure_recovery` (give-up variant)

`tool_failure_recovery` (the sibling family to `tool_failure_recovery_retry`, where the correct
behavior is to recognize the failure as unrecoverable and mark the output unresolved rather than retry)
collapsed to **0.000 on 11 of 12 (architecture, seed) combinations**, with a single exception (A, seed
17: 0.486). Stage 4 reported this family in the 0.162–0.457 range (partially met, per
`stage4-pro-readiness-assessment.md` criterion 6) — Stage 5's result is a clear regression relative to
that baseline. The most plausible cause, not yet confirmed by a targeted trace: the oversampling fix
(`stage5-retry-and-regression-fixes.md` §2) raises `tool_failure_recovery_retry`'s per-epoch exposure
2.5×, while its sibling `tool_failure_recovery` received no corresponding boost — if the model is
learning a single shared "what do I do after a failure" policy conditioned imperfectly on the new
retry-state features, over-exposure to the retryable branch could be crowding out correct behavior on
the non-retryable branch. This is flagged as a **new, specific, actionable regression for the next
iteration** (give `tool_failure_recovery` its own oversampling weight, and add a contrastive retryable-
vs-non-retryable training pair the way `contrast_single_vs_ambiguous` already contrasts single vs.
ambiguous), not glossed over.

## 4. Output-count / type / value accuracy, overall (all 13 families)

| architecture | seed 17 | seed 29 | seed 43 | mean exact match |
|---|---|---|---|---:|
| A | EM 0.549, count 0.819, type 0.651, value 0.677 | EM 0.498, count 0.767, type 0.638, value 0.601 | EM 0.351, count 0.654, type 0.506, value 0.397 | 0.466 |
| A+ | EM 0.527, count 0.753, type 0.551, value 0.591 | EM 0.502, count 0.703, type 0.504, value 0.471 | EM 0.539, count 0.758, type 0.598, value 0.631 | **0.523** |
| B+ | EM 0.399, count 0.730, type 0.510, value 0.351 | EM 0.362, count 0.632, type 0.534, value 0.373 | EM 0.305, count 0.686, type 0.506, value 0.346 | 0.355 |
| C+ | EM 0.265, count 0.641, type 0.370, value 0.197 | EM 0.539, count 0.867, type 0.623, value 0.568 | EM 0.385, count 0.810, type 0.637, value 0.398 | 0.397 |

(Full source: `checkpoints/stage5/stage5-acceptance-evaluation-report.json`.) A+ has the highest mean
and, notably, the smallest spread across seeds (0.502–0.539) of any architecture — see
`stage5-arch-aplus-and-ablation-study.md` §2b/§3 for the full cross-benchmark analysis of what this
does and does not establish.

## 5. Summary

The Frozen Acceptance Test confirms the `tool_failure_recovery_retry` fix is real and substantial (§1,
3 of 4 architectures), confirms A+ as the most consistent single-benchmark performer here (§4), but also
surfaces that **zero-family-elimination (Criterion 3) remains unmet** — a broader set of families than
Stage 4 flagged (8 of 13) still hit exact zero on at least one seed for every architecture — and
surfaces **one clear new regression** (§3, `tool_failure_recovery`) introduced as a side effect of this
stage's own oversampling fix. Both are carried forward as open items into
`stage5-pro-readiness-gate-verdict.md`.
