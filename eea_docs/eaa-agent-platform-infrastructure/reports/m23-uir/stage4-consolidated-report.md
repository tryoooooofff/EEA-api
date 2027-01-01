# Stage 4 Consolidated Report — NLA M23-UIR

> **PATH REDIRECTION NOTICE (restated).** Requested paths `training/nla/m11/` / `reports/m11/` remain
> occupied by the unrelated "NLA M1.1" milestone and are never written to; all Stage 4 deliverables live
> under `training/nla/m23-uir/` and `reports/m23-uir/`, 1:1 mapped onto the directive's requested
> filenames (see `00-stage0-stage1-audit.md`).

## 1. Executive summary

Stage 4 set out to fix the pilot's (Stage 3) confirmed 0.000-exact-match failures and its
teacher-forced/free-running gap via a mandatory failure-driven loop. The dominant finding: **most of
the pilot's apparent model-capability failures were in fact infrastructure bugs in the free-running
evaluation harness**, not weaknesses in the trained models. Four such bugs were root-caused, fixed, and
verified via a from-scratch deterministic oracle baseline that now reaches **100% exact match on all 13
task families across all 4,745 rows of all 4 dataset splits** — proof the fixed infrastructure is
internally self-consistent before trusting any model result built on top of it. Retraining the three
unchanged historical architecture candidates (A/B/C) on this corrected infrastructure and a freshly
generated 13-family dataset raised free-running test exact match from the pilot's **10.1–13.8%** to
**36.6–55.5%** (mean across 3 seeds) — with 7 of the pilot's 8 confirmed 0.000-exact-match families now
solidly non-zero. A genuine, smaller generalization gap remains (train 95–100% vs. test 37–56%,
free-running) and was isolated, via per-head teacher-forced comparison, to the natural-language
**understand/parse step specifically** (1.000→0.39–0.70 per-head accuracy), while all mechanical
plan/tool/chain/done heads generalize well (93–100% on both splits) — a precise, falsifiable, confirmed
result, not a guess. The Phase 2 (Pro) readiness gate remains **NOT MET**, but is measurably closer
across most of its criteria than at the end of Stage 3 (`stage4-pro-readiness-assessment.md`).

## 2. Stage 4 task-by-task status

| Directive item | Status |
|---|---|
| 1. Repo/sandbox preflight | **Completed** |
| 2. Inspect all M11 implementation/reports | **Completed** |
| 3. Reproduce failures with full execution traces | **Completed** — `scripts/stage4_trace.py`; root cause identified for every traced failure |
| 4. Build a deterministic scripted reference agent | **Completed** — `scripts/s4_deterministic_baseline.py`, 100% exact match on all 13 families × 4 splits |
| 5. Multi-output representation + Goal Manager | **Completed** (representation, carried over from Stage 2/3) / **Implemented** (Goal Manager, orchestration-layer instrument — `stage4-multi-output-design.md`) |
| 6. Structured tool-observation/error protocol | **Completed** — `ERROR_TYPES`/`RETRYABLE_ERRORS` taxonomy, with one documented minor unreconciled inconsistency (`stage4-root-cause-analysis.md` §7) |
| 7. Fresh Stage 4 diagnostic/training/validation/acceptance datasets | **Completed** — 13 families × 6 wordings, 3,380/455/455/455 rows, 0 integrity errors |
| 8. Teacher-forced/free-running gap: 4 controlled experiments | **Partially completed** — Experiment A (re-run post-fix) completed and is the headline result; B/C/D designed but not implemented (`stage4-free-running-training.md` §4) |
| 9. Improve 300K architecture candidates while preserving A/B/C as baselines | **Not started** — A/B/C preserved and retrained unchanged; no new architecture designed this stage (`stage4-architecture-comparison.md` §1) |
| 10. Fresh multi-output/tool-recovery/unified free-running benchmarks | **Completed** — `stage4-benchmark-results.md` |
| 11. Pro-readiness reassessment (7-point gate) | **Completed** (the assessment) — gate itself remains **Blocked/Not met** (`stage4-pro-readiness-assessment.md`) |

## 3. What was built, by file (all under `training/nla/m23-uir/`)

`scripts/`:
- `s4_state.py` — forked schema: `MAX_STEPS=26`, new `ready_to_verify` action, `ERROR_TYPES`/
  `RETRYABLE_ERRORS`, Bug-A-fixed `resolve_tool_operands(..., known_count)`, `build_step_features`, and
  the new `GoalManager` 7-state lifecycle tracker.
- `s4_dataset.py` — 13-family generator (12 pilot-equivalent families + the new
  `fam_tool_failure_recovery_retry`), independent integrity verifier (fixed a false-positive bug in its
  own replayed-output lookup this session), 0 integrity errors / 0 value mismatches across 4,745 rows.
- `s4_model.py` — the unchanged A/B/C architectures, forked only to import `s4_state`.
- `s4_trainer.py` — unchanged teacher-forced training logic, repointed to Stage 4 paths; confirmed to
  never load `acceptance.jsonl`.
- `s4_evaluator.py` — the fixed free-running control loop (Bugs A/B/C fixes), plus the new `GoalManager`
  instrumentation.
- `s4_deterministic_baseline.py` — the oracle/regression-test agent (Part II item 4), 100% exact match.
- `s4_tests.py` — 8 unit/regression tests covering every fixed bug and task-state transition.
- `stage4_trace.py` — the diagnostic tracer used for initial root-causing (pre-existing this session).

`data/stage4/` — 3,380/455/455/455-row train/validation/test/acceptance split, `tokenizer.json`
(340-token vocab fit on Stage 4 text), `generation-report.json`.

`checkpoints/stage4/` — 9 trained checkpoints (A/B/C × seeds 17/29/43, ~298–301K params each),
`stage4-training-log.jsonl`, `stage4-training-summary.json`, and 4 evaluation reports (one per split).

## 4. Headline results

- **Free-running end-to-end exact match (test split, mean across 3 seeds): A 55.5%, B 41.2%, C 36.6%**
  — up from the pilot's A 10.1%, B 11.0%, C 13.8%. Architecture ranking **reversed** from the pilot
  (`stage4-architecture-comparison.md` §5).
- **Deterministic oracle baseline: 100% exact match, all 13 families, all 4,745 rows across 4 splits**
  — proves the infrastructure itself (not model quality) is now correct.
- **4 confirmed bugs fixed** (variadic-tool ref contamination; chain-continuation mode-schedule
  mismatch; failure→replan mode-schedule mismatch; zero-tool-call goal paths), each root-caused via a
  ranked-hypothesis-then-discriminating-experiment cycle, each with a standing regression test.
- **Teacher-forced/free-running gap root cause identified**: concentrated in the understand/parse step
  (output-type classification from raw text), not in execution mechanics — confirmed by per-head
  teacher-forced train-vs-test comparison (`stage4-free-running-training.md` §3).
- **Two honest regressions reported, not hidden**: `single_step_en`/`single_step_zh` dropped from the
  pilot's 0.886/0.543 to 0.435/0.330 (best architecture); `ambiguous` dropped from the pilot's
  (shortcut-derived) 1.000 to a more honestly-measured 0.429 (`stage4-benchmark-results.md` §3).
- **One confirmed, unresolved open gap**: `tool_failure_recovery_retry` (the new retry-then-succeed
  family) scores 0.000–0.210 mean exact match across architectures — infrastructure proven correct via
  the oracle, but no trained model learns it reliably (`stage4-tool-failure-recovery.md` §3).

## 5. Deliverables checklist

| Deliverable | Status |
|---|---|
| `stage4-root-cause-analysis.md` | **Completed** |
| `stage4-multi-output-design.md` | **Completed** |
| `stage4-tool-failure-recovery.md` | **Partially completed** (documented open gap) |
| `stage4-free-running-training.md` | **Partially completed** (Experiment A completed; B/C/D designed-but-not-implemented) |
| `stage4-architecture-comparison.md` | **Completed** |
| `stage4-benchmark-results.md` | **Completed** |
| `stage4-pro-readiness-assessment.md` | **Completed** (gate itself: Blocked) |
| `stage4-consolidated-report.md` | **Completed** (this document) |

## 6. Production safety boundaries — reconfirmed unchanged

No changes were made to Gen1/Gen2/production Brain/M2/Tool Registry/Critic/historical checkpoints; all
Stage 4 work stays in the research namespace `training/nla/m23-uir/`; the deterministic Calculator
(`m23_tools.py`) is reused unchanged and is the only source of any numeric value in any generated row or
evaluation; no fabricated tool results are possible by construction (verified by the 100%-matching
oracle, which would surface any divergence).

## 7. Recommended next steps (not started this stage, in priority order)

1. Close the `tool_failure_recovery_retry` gap (`stage4-tool-failure-recovery.md` §3).
2. Investigate/remediate the understand/parse-step generalization bottleneck directly (more wording
   diversity per family, and/or a stronger text encoder) — the single highest-leverage lever identified
   this stage, per `stage4-free-running-training.md` §3.
3. Investigate the `single_step_en`/`single_step_zh` regression against the pilot before concluding it
   is an acceptable multi-family-capacity trade-off.
4. Re-run the architecture comparison with more seeds once (1)/(2) land, since the current A>B>C
   ranking could shift.
5. Reconcile `RETRYABLE_ERRORS` vs. `classify_error()`'s `empty_operand_list` inconsistency
   (`stage4-root-cause-analysis.md` §7) before extending the error taxonomy further.
6. Only after (1)–(4): re-run the Pro-readiness gate checklist (`stage4-pro-readiness-assessment.md`)
   and reconsider Phase 2 entry.
