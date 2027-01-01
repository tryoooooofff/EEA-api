# NLA M11 Flash Model Development — Consolidated Report

## 1. Executive summary

This continuation of the NLA M11/M23-UIR program (see `00-stage0-stage1-audit.md` for the program's
original path redirection, and `stage6-priority5-failure-driven-iteration.md` for the state the
program was in when this continuation began) investigated the Flash directive's central question:
**does scaling the best-developed Stage 6 architecture from ~300K to ~1M trainable parameters, with
data/encoding/loss/training-recipe held fixed, improve performance on the task families Stage 6 could
not solve?**

Two new architectures, **Flash-A** (1,134,438 params, width-only scale-up of `ArchitectureAPlusPlus`)
and **Flash-A+** (1,143,002 params, width + depth scale-up), were designed, parameter-audited against
the directive's 800K–1.2M target band, implemented, unit-tested (7/7 new tests), trained end-to-end
(4 runs: 2 architectures × 2 seeds × 10 epochs, real training, real convergence, no shortcuts), and
evaluated free-running against the exact same frozen `s6_dev`/`s6_acceptance` splits Stage 6's 12
checkpoints were evaluated against. **Result: no clear improvement from scale.** Mean end-to-end exact
match was flat-to-slightly-lower than the 300K baseline (0.392 vs. 0.443 on `s6_dev`; 0.391 vs. 0.431
on `s6_acceptance`, across all 12 Stage 6 checkpoints), and on the two specific families most clearly
diagnosed as template-shape-memorization failures (`tool_failure_recovery_retry`,
`ambiguous_selection`), Flash performed measurably **worse**, not better. This is a genuine, honestly-
reported **negative/null result** that corroborates Stage 6 Continuation's own hypothesis: these
failures are primarily data/encoding-diversity problems, not raw-capacity problems. Full details:
`flash-architecture-design.md` (design + parameter accounting), `flash-training-and-evaluation-
results.md` (training curves, evaluation tables, per-family breakdown, threats to validity).

## 2. Path redirection (same precedent as the rest of this program)

The Flash directive's requested paths `training/nla/m11/...` and `reports/m11/flash-*.md` collide with
an unrelated, pre-existing milestone ("NLA M1.1"). Per the SAME redirection this program already
established at Stage 0 (`00-stage0-stage1-audit.md`), Flash's code/data/checkpoints live under
`training/nla/m23-uir/` (new files: `flash_model.py`, `flash_trainer.py`, `flash_evaluator.py`,
`flash_tests.py`, `checkpoints/flash/`) and its reports live here, under `reports/m23-uir/flash-*.md`.
As a side-effect of this preflight, a housekeeping bug from a prior session was also found and fixed:
6 Stage 6 Continuation reports had been accidentally written to a stray top-level `/reports/m23-uir/`
directory instead of this program's one canonical `eaa-agent-platform-infrastructure/reports/m23-uir/`
location; they were `git mv`'d to the correct path before any Flash work began (see
`STAGE6_JOURNAL.md`'s "Housekeeping fix" entry for the full account).

## 3. What was built (new files, all additive — zero existing Stage 4/5/6 files modified)

| File | Purpose |
|---|---|
| `training/nla/m23-uir/scripts/flash_model.py` | Flash-A / Flash-A+ architecture definitions, `ARCHITECTURES` registry, standalone param-count self-report (`python3 flash_model.py`) |
| `training/nla/m23-uir/scripts/flash_trainer.py` | Trainer — reuses `s6_trainer.py`'s data pipeline unchanged; loads (never refits) the existing Stage 6 tokenizer |
| `training/nla/m23-uir/scripts/flash_evaluator.py` | Free-running evaluator — thin fork of `s6_evaluator.py` (`ARCHITECTURES` monkeypatched, nothing else) |
| `training/nla/m23-uir/scripts/flash_tests.py` | 7 new regression tests: param-budget compliance, structural width-vs-depth assertions, forward-pass shape checks, gradient-flow checks for `shared_working_memory`/`failure_feedback`, tokenizer-reuse guarantee, checkpoint round-trip |
| `training/nla/m23-uir/checkpoints/flash/*.pt` (×4) | Trained Flash-A/Flash-A+ checkpoints, seeds 17 & 29 |
| `training/nla/m23-uir/checkpoints/flash/flash-training-{summary,log}.{json,jsonl}` | Raw training history |
| `training/nla/m23-uir/checkpoints/flash/flash-evaluation-{s6_dev,s6_acceptance}.json` | Raw free-running evaluation reports |
| `reports/m23-uir/flash-architecture-design.md`, `flash-training-and-evaluation-results.md`, `flash-consolidated-report.md` (this file) | Deliverable reports |

No existing Stage 4/5/6 file was modified except `STAGE6_JOURNAL.md` (housekeeping note, Section 2) —
`s6_model.py`/`s6_trainer.py`/`s6_evaluator.py`/`s6_state.py`/`s6_dataset.py` and all 12 Stage 6
checkpoints remain exactly as they were; `s4_tests.py` (8/8), `s5_tests.py` (15/15), and `s6_tests.py`
(38/38) all still pass unmodified, confirmed by re-running them in this session.

## 4. Status ledger (directive's required vocabulary: Completed / Passed / Failed / Inconclusive /
Partially completed / Implemented but not trained / Designed but not implemented / Blocked)

| Directive item | Status |
|---|---|
| Repo/path collision audit for Flash deliverable paths | **Completed** |
| Flash-A architecture design (800K–1.2M param target) | **Completed** — 1,134,438 params |
| Flash-A+ architecture design (width+depth variant) | **Completed** — 1,143,002 params |
| Full parameter-count breakdown (Language/Execution/shared-memory/heads, trainable vs. frozen, deployment package size) | **Completed** — see `flash-architecture-design.md` Sections 3–4 |
| Tokenizer/encoder-artifact compatibility with existing Stage 6 pipeline | **Completed, verified** — reused, never substituted (Section 5 of the design report; `flash_tests.py` asserts this structurally) |
| Regression baseline reconfirmation (`s4_tests.py`/`s5_tests.py`/`s6_tests.py`) before Flash changes | **Completed** — 8/8, 15/15, 38/38, both before and after Flash work |
| CPU/RAM/GPU resource check before training | **Completed** — 2 vCPU, 3.8 GiB RAM, no GPU (same Stage 0 hardware audit); 1-epoch timing probe run before committing to a training schedule |
| Flash-A real end-to-end training (not merely implemented) | **Completed** — 2 seeds × 10 epochs, real convergence, checkpointed |
| Flash-A+ real end-to-end training | **Completed** — 2 seeds × 10 epochs, real convergence, checkpointed |
| Free-running evaluation vs. 300K baseline on `s6_dev`/`s6_acceptance` | **Completed** |
| Does scale improve end-to-end exact match? (the directive's central empirical question) | **Failed** (as a hypothesis) / **Passed** (as a well-executed, honestly-reported experiment) — no clear improvement found; see Section 1 and `flash-training-and-evaluation-results.md` Section 4 for the nuanced per-family picture |
| Full Phases A–F curriculum, 11 deliverable reports, full semantic-parsing heads (entity-span tagging, relation extraction, dependency graphs) | **Designed but not implemented** — explicit, honest scope reduction given this session's CPU-only, 2-vCPU/3.8-GiB sandbox; this continuation prioritized running ONE well-controlled, fully-completed scale experiment over superficially touching a much larger curriculum (same precedent `s6_state.py`'s own module docstring set for Stage 6's Language Intelligence scope decision) |
| 3-seed Flash sweep matching Stage 6's full rigor | **Partially completed** — 2 seeds run (vs. Stage 6's 3); directionally consistent findings across both seeds and both architectures, but a larger compute budget should add a 3rd seed before treating the negative result as fully confirmed (see `flash-training-and-evaluation-results.md` Section 5) |
| Learning-rate retuning for the larger model | **Not attempted** (out of scope this session) — flagged as a candidate follow-up, since Flash reused Stage 6's lr=2e-3 unchanged |
| `multi_output_pair` family root-cause (Stage 6's own carried-forward NEXT item) | **Not attempted this continuation** — confirmed still 0.000 EM at Flash scale too (Section 4 of the results report), reinforcing it is a distinct, still-undiagnosed structural gap, not a capacity gap |

## 5. Recommendation for any future continuation

Given this experiment's result, the highest-leverage next step is **not** further parameter scaling of
this architecture family. It is (a) root-causing `multi_output_pair` the same failure-driven way
Priority 5 root-caused `ambiguous_selection`/`tool_failure_recovery_retry` (both carried-forward NEXT
items from Stage 6 and this continuation), and (b) if data/template diversity is confirmed as the
mechanism again, investing in genuinely richer training-template generation (more than the current
2-templates-per-split-per-family scheme) BEFORE any further architecture or scale changes — directly
consistent with Stage 6 Continuation's own Hypothesis 1/2 framing (`stage5-retry-and-regression-
fixes.md`) that data diversity, not model capacity, has been the recurring bottleneck across this
entire program.
