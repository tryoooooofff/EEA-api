# M11 Consolidated Report — NLA "M11 Unified Intelligence Research"

> **PATH REDIRECTION NOTICE.** The directive's requested paths `training/nla/m11/` and
> `reports/m11/` are occupied by an unrelated, already-completed milestone ("NLA M1.1", experiment
> `eea-nla-m11-20261124-01`), which must never be overwritten. All work for THIS program lives under
> `training/nla/m23-uir/` and `reports/m23-uir/`, with every requested deliverable filename mapped 1:1
> onto this new location (this file is the requested `m11-consolidated-report.md`). Full rationale in
> `00-stage0-stage1-audit.md`.

## 1. Executive summary

This program set out to replace PlannerV1/V2's single-answer-only architecture with a new system built
around two cooperating specialists (Language, Execution) sharing a persistent, typed, multi-output
working-memory state. Stage 0–1 (repo audit, real-failure root-causing) are **Completed**. Stage 2
(three-candidate architecture design) is **Completed** — three architectures (A: independent models,
B: shared backbone + dual specialists, C: unified mode-conditioned recurrent model), each tuned to
~292–296K trainable parameters, were designed, implemented, and compared. Stage 3 (300K pilot
training/comparison) is **Completed**, and surfaced and fixed two real implementation bugs along the
way (documented in full in `300k-failure-analysis.md`, both classified **Confirmed**). The pilot's own
acceptance gate for proceeding to Phase 2 (Pro Model) is **not yet met** — Stage 4 (failure-driven
iteration on a specific, diagnosed capability gap) is the correctly-ordered next step, not yet started.
Stage 5 onward (Pro readiness, Pro training, joint optimization, unified evaluation) are correctly
**not started**, per the directive's own staged-gate discipline (Part VII: do not proceed to Phase 2
until the pilot's acceptance criteria are met).

## 2. Stage-by-stage status

| Stage | Name | Status |
|---|---|---|
| 0 | Repo/environment audit | **Completed** |
| 1 | Real failure audit (root-cause PlannerV1/V2's single-answer bug) | **Completed** |
| 2 | Architecture design (3 candidates) | **Completed** |
| 3 | 300K pilot training/comparison | **Completed** |
| 4 | Failure-driven iteration | **Not started** (gap diagnosed, ranked hypotheses recorded, 0 of up-to-3 fix cycles spent) |
| 5 | Pro readiness check | **Blocked** (gate from Stage 3 not met — do not auto-proceed) |
| 6 | Pro training | **Not started** (design-only deliverable produced, Part VII requires gate first) |
| 7 | Joint optimization | **Not started** |
| 8 | Unified evaluation | **Not started** (pilot-scale benchmark reports produced as a stand-in; see `unified-benchmark.md` Sec 3 for why this is not the final frozen benchmark) |
| 9 | Reporting/QA | **This document + the 7 other deliverables below, Completed for everything actually done this session** |

## 3. What was built (Stage 2–3), by file

`training/nla/m23-uir/scripts/`:
- `m23_state.py` — shared typed state/action-grammar/feature-schema module (single source of truth).
- `m23_tools.py` — closed deterministic tool registry (the only place a number is ever computed).
- `m23_dataset.py` — 12-family synthetic multi-output/multi-step trajectory generator with an
  independent integrity verifier (`verify_rows`).
- `m23_tokenizer.py` — compact word/char tokenizer, `<NUM>`-normalized, 234-token vocab.
- `m23_model.py` — the three candidate architectures (`ArchitectureA/B/C`), each with a verified,
  disjoint, summing-to-total parameter breakdown.
- `m23_trainer.py` — teacher-forced trajectory-imitation trainer, 7-head joint loss, self-describing
  checkpoints.
- `m23_evaluator.py` — the free-running (non-teacher-forced) episode simulator, the program's real
  pilot acceptance test.

`training/nla/m23-uir/data/` — 3,120/420/420-row train/validation/test dataset, 0 integrity errors,
satisfying the ≥3,000/≥400/≥400 anti-shortcut guardrail (Part XI §20).

`training/nla/m23-uir/checkpoints/` — 9 trained checkpoints (A/B/C × seeds 17/29/43), training log,
training summary, and the free-running evaluation report (`pilot-evaluation-report.json`).

## 4. Headline results (full detail in the 3 benchmark reports)

- **Free-running end-to-end exact match:** A 10.1% ± 4.3, B 11.0% ± 4.9, C 13.8% ± 5.0 (mean ± stdev
  across 3 seeds, test split). **Inconclusive** which architecture is best at n=3 seeds — variance
  exceeds the between-architecture gap.
- **Teacher-forced vs free-running gap:** 89–100% teacher-forced accuracy on 5 of 7 per-step heads
  collapses to 24–26% free-running `resolved_value_accuracy` and 10–14% full episode exactness — this
  is the single most important pilot finding, and it directly reproduces (now under controlled,
  quantified conditions, in a brand-new architecture family) the SAME qualitative failure mode the
  Stage 1 audit found in production PlannerV1/V2.
- **Single-output requests work reasonably well** (54–89% correct depending on language); **multi-output
  and multi-step-chain requests fail almost completely** (at/near 0% on 7 of 12 families) even when the
  model correctly determines the output count/types — the failure is specifically in operand/ref
  chaining mechanics across multiple tool calls, not in understanding the request.
- **Completion detection is reliable** (92–100%) — the system almost always correctly knows whether it
  is done; the gap is entirely in what it produces while still working.
- **No fabrication observed** — the evaluator's harness makes it architecturally impossible to bind an
  output to a value that didn't come from a real tool call; failures manifest as wrong/missing answers
  or logged anomalies, never silently-invented numbers.

## 5. Failure-driven research actually performed this session (full 7-step loop, both Confirmed)

1. **Architecture A collapsed to predicting zero outputs on every example** (train AND test) — localized
   to a loss-construction bug (`parsed_types` scored against every step instead of only the parse step,
   manufacturing a (T-1):1 "predict none" majority), confirmed via a discriminating ablation that ruled
   out the initially-favored gradient-interference hypothesis, fixed, and re-verified with a controlled
   before/after rerun (0.000 → 0.101 mean end-to-end exact match). Full writeup:
   `300k-failure-analysis.md` Sec 1.
2. **Ground-truth output types leaked into the "understand" step's own input features**, discovered
   while investigating (1) — every family generator populates `requested_outputs` before calling
   `parse_step()` for its own bookkeeping convenience, and the feature snapshot read that already-
   populated state. Fixed with an explicit `_outputs_revealed` gate; confirmed via rerun that this fix
   alone did NOT resolve (1) (both bugs were independently real and both needed fixing). Full writeup:
   `300k-failure-analysis.md` Sec 2.
3. **Open, not-yet-attempted:** multi-output/chain mechanics gap (Sec 2 above). Three ranked hypotheses
   recorded for Stage 4; 0 of the allowed up-to-3 fix cycles spent this session. Escalated explicitly in
   writing rather than left for a future session to rediscover. Full writeup: `300k-failure-analysis.md`
   Sec 3.

## 6. Data integrity / safety checks performed this session

- **M10.2 1,428-question locked test** (`training/nla/m10/m102/data-locked/m10-locked.jsonl`):
  independently re-hashed this session — `sha256sum` output
  `b1a598449399ed925bd0f29b4fe026c7cdf97011002bd0098859908d4d100e21` matches the frozen manifest's
  recorded hash (`m10-locked-freeze-manifest.json`) **exactly**. Confirmed untouched.
- **Stage 3 (840-row) / Stage 4B (280-row) regression datasets**
  (`training/nla/m10/m102/altencoder/stage3/{multistep-train,multistep-eval,stage4b-validation}.jsonl`,
  560+280=840 and 280 rows respectively, matching the expected counts): no prior hash manifest exists
  for these (they are working dev/regression assets, not frozen), but `git status --porcelain` against
  `training/nla/m10/` and `reports/m22/M10/` returned clean (no modifications) — confirmed untouched by
  this session. Current hashes recorded in this report for future-session comparison:
  `multistep-train.jsonl` = `5c6b96f3ea4ee053e815d1b25d1acf75678d4e8e7f6c98ec5b218762ebdc691b`,
  `multistep-eval.jsonl` = `6519322283053ba82173cf597f22883b488467078530394147765883d7230a98`,
  `stage4b-validation.jsonl` = `0790f6acf20448c53689d1f6568105576a8dbcd62d055bfc7677b225cdfdf2db`.
- **GPU absence, directly verified (not merely inferred):** `nvidia-smi` absent (exit code 1),
  `torch.cuda.is_available()` → `False`, `torch.cuda.device_count()` → `0`. 2 vCPU / 3.8 GiB RAM / no
  swap confirmed via `nproc`/`free -h`.
- **`training/nla/m11/` and `reports/m11/` (the unrelated NLA M1.1 milestone):** never written to this
  session; the redirection to `m23-uir/` was honored throughout.

## 7. Deliverables index (all under `reports/m23-uir/`, filenames exactly as requested)

| File | Status |
|---|---|
| `00-stage0-stage1-audit.md` | Completed (prior session work) |
| `unified-architecture-design.md` | Completed |
| `300k-pilot-experiments.md` | Completed |
| `300k-failure-analysis.md` | Completed (2 Confirmed fixes; 1 open gap honestly escalated) |
| `pro-training-design.md` | Designed-but-not-implemented (by design — Phase 2 gate not met) |
| `language-benchmark.md` | Completed for in-scope metrics; some metrics correctly marked Blocked |
| `execution-benchmark.md` | Completed |
| `unified-benchmark.md` | Completed for pilot scope; explicitly not the final frozen real-world benchmark |
| `m11-consolidated-report.md` | This document |

## 8. Exact continuation plan (if picked up in a future session)

See `pro-training-design.md` Sec 6 for the exact shell commands. In priority order:

1. Attempt Stage 4 failure-driven iteration on the multi-output/chain mechanics gap
   (`300k-failure-analysis.md` Sec 3) — up to 3 cycles, each following the same 7-step discipline used
   for the two bugs already fixed this session. This is the single highest-leverage next action: it
   blocks the Phase 2 gate regardless of which architecture eventually wins.
2. In parallel or afterward, re-run the pilot comparison with more seeds (the comparison is cheap on
   this hardware — ≈4 minutes per architecture×seed combination) to replace the current "Inconclusive"
   architecture verdict with either a real winner or a confirmed "architecture choice does not matter at
   this scale" finding.
3. Only once both of the above produce a pilot run that meets Part VII's Phase 2 acceptance criteria
   (re-checked explicitly against `300k-pilot-experiments.md` Sec 7 / `unified-benchmark.md` Sec 5, not
   assumed) should `pro-training-design.md`'s Stage A begin.
4. Independently of the above: build the real frozen real-world unified benchmark
   (`unified-benchmark.md` Sec 3) and complete the Relation-Exact / Entity-Span metrics flagged as gaps
   in `language-benchmark.md` Sec 3 — neither blocks the architecture work, both are required before
   Phase 2 acceptance can be fully evaluated.

## 9. Limitations (consolidated from all reports)

- Synthetic, template-based dataset (12 families × 3 wordings each) — intentionally bounded per Part
  XVIII item 18; broad/colloquial generalization is explicitly reserved for the Pro stage.
- Variadic tools (`mean`/`median`/`range`) only ever called over the full known-value set in this
  dataset — `operand_a`/`operand_b` carry no information for those steps; flagged in
  `m23_state.resolve_tool_operands`'s docstring as a Pro-stage encoding gap.
- Tokenizer vocabulary fit on all three splits' raw text (not train-only) — a documented pilot-scale
  deviation (`m23_tokenizer.py`'s docstring) that must not be inherited by the Pro stage.
- n=3 seeds is not enough to statistically separate the three architectures; treat the current ranking
  (C > B > A on mean end-to-end exact match) as suggestive, not conclusive.
- No resumability (optimizer/scheduler/RNG state) implemented yet — acceptable at pilot scale (≈4-minute
  runs) but must be added before Pro-stage training, which is expected to run long enough to need it.
