# Stage 6 Experiment Journal (persistent working log; survives context cuts)

Purpose: Part IX requires a persistent experiment journal so sandbox resets / context cuts do not erase
research conclusions. This file is the raw, chronological lab notebook; the polished `stage6-*.md`
reports in `reports/m23-uir/` are the synthesized deliverables derived from it.

## Preflight (this session)

- Branch `arena/8af9364e-eea` at `20b8f34` confirmed — matches the directive's starting commit exactly.
- `git status` clean, `git diff --stat HEAD` empty — working tree matches HEAD exactly, no corruption.
- Spot-checked `stage5-A-seed17.pt` sha256 against the git blob at HEAD — identical
  (`21e10477fdfa909525bfff201fc17d0f67188a95c3862dd9de2e9c0c61976f61`). No silent corruption.
- `.venv` (torch 2.15.0+cu132) intact, no recovery needed.
- `s4_tests.py` 8/8 PASS, `s5_tests.py` 15/15 PASS — re-verified before starting any Stage 6 change.
- All 12 Stage 5 checkpoints present under `checkpoints/stage5/`, all 6 Stage 5 data files present
  under `data/stage5/`, all 9 `s5_*.py` scripts present under `scripts/`. Nothing missing.

## Part II: intra-specialist gradient diagnostic (Section 22)

- Built `s6_gradient_probe.py`: `intra_specialist_cosine(model, rows, tok, device)` measures
  cos(theta) between two family-groups' loss gradients restricted to a single specialist's OWN
  params (distinct from the pre-existing cross-module `gradient_diagnostics()` in `s5_trainer.py`,
  which only covers `shared_param_groups()` and is empty/zero for Architecture A by construction).
- Ran on `checkpoints/stage5/stage5-A-seed17.pt` (s5_dev, n=25/family):
  - Language {single_step/ambiguous} vs {multi_output/retry}: cos_theta=+0.000675 (near-zero),
    norms 5.497 / 10.108.
  - Execution {normal_step} vs {retry_recovery}: cos_theta=-0.0555 (slightly negative),
    norms 0.1236 / 3.269 (normal_step's gradient is tiny relative to retry_recovery's).
- Ran the SAME probe on a FRESH, untrained Architecture A (same family groups, n=20/family) as a
  baseline control: Language cos_theta=+0.796 (norms 0.608/0.482), Execution cos_theta=+0.947
  (norms 1.794/1.897).
- Interpretation: strongly positive cosine at init (shared random weights correlate all gradient
  directions) collapses to near-zero/negative after training -- evidence of genuine
  training-induced family specialization/potential competition WITHIN a specialist's own
  parameters. This is a NEW finding, distinct from the already-known cross-module zero-conflict
  result for Architecture A. Not yet swept across other architectures/seeds; still needs to feed
  into Part II's evidence table and Part VI's final diagnostics report before any conclusion is
  drawn about causality for the oversampling regression.

## Part III: Language Intelligence upgrade -- dataset/state fork (s6_state.py, s6_dataset.py)

Scope decision (documented up front, per Section 23's budget warning against bulky heads): Stage 6
implements 3 cheap, shared-hidden-rep targets -- `ambiguity_status` (clear/ambiguous),
`missing_info` (complete/missing), `num_requested_outputs` (0..MAX_OUTPUTS) -- rather than the full
10-objective language upgrade in the directive. Full entity-span tagging, relation extraction,
quantity-role labeling, dependency graphs, and coreference resolution are explicitly SCOPED OUT this
stage and will be documented as "designed but not implemented" in the final language-understanding
deliverable.

- `s6_state.py`: forks `s5_state.py` (full re-export, zero risk to Stage 5 checkpoints/FEATURE_DIM),
  adds an extended `StepLabel` with the 3 new optional fields (populated ONLY on the "parse"/
  "understand" step, exactly like `parsed_output_types` already is -- every other step's value is
  `None`), plus vocab constants (`AMBIGUITY_STATUSES`, `MISSING_INFO_STATUSES`,
  `NUM_REQUESTED_OUTPUTS_CLASSES`).
- `s6_dataset.py`: forked from `s5_dataset.py`.
  - `EpisodeBuilder.parse_step` now accepts `ambiguity_status`/`missing_info` (default
    "clear"/"complete") and auto-derives `num_requested_outputs` from `len(output_types_in_order)`
    -- never a second, independently hand-specified number that could drift out of sync.
  - CAUGHT BUG (own fork-and-forget pattern this project has hit before, e.g. FEATURE_DIM drift):
    `dataclasses_asdict_steplabel` did not originally serialize the 3 new fields -- they would have
    been silently dropped from every row written to disk despite being correctly set in memory.
    Fixed and covered by `s6_tests.py::test_steplabel_serialization_includes_new_fields`.
  - `fam_ambiguous` relabeled: `missing_info="missing"` (zero known values -- genuinely a missing-
    info case, not selection-ambiguity). Distinguished from the NEW `fam_ambiguous_selection`
    family (values present, operation/subset genuinely unclear, `ambiguity_status="ambiguous"`).
    GAP CLOSED: before this family existed, NO family in the dataset ever set
    `ambiguity_status="ambiguous"`, which would have made that target a trivial constant-"clear"
    head with zero positive training signal -- directly targets the Stage 5 Natural Expression
    Benchmark's `ambiguous_requiring_clarification` 0.000-everywhere finding, which Stage 5 only
    ever EVALUATED, never trained on.
  - Added 4 new retry-variety families (Part V item 12): `fam_retry_gcd` (different tool, different
    failure precondition -- gcd(0,x) is well-defined, only gcd(0,0) fails, so this family needed a
    custom two-zero-decoy construction rather than reusing the shared `_retry_episode` helper --
    caught via an assertion failure during testing and fixed), `fam_retry_lcm_decoy_second` (decoy
    operand in position 2 instead of Stage 5's always-position-1, to test the model doesn't learn a
    position-based shortcut), `fam_retry_after_prior_success` (retry-affecting-only-one-of-two-goals;
    an earlier COMPLETED goal must never be disturbed), `fam_retry_then_dependent_step` (retry
    followed by a dependent step that must not be mistaken for another retry attempt).
  - Added 5 natural-phrasing TRAINING families (`NATURAL_TRAIN_FAMILIES`, train/s6_dev only, never
    in acceptance): colloquial English, colloquial Chinese, a natural multi-answer single-sentence
    shape (targets the Stage 5 `multi_answer_single_sentence` completeness-0.000 finding), mixed
    Chinese+English-technical-term phrasing, and a natural-phrasing missing-info abstention shape.
  - Family-set structure: `STAGE5_ACCEPTANCE_FAMILIES` (13, frozen, alias `ACCEPTANCE_FAMILIES` kept
    for backward compat) + `STAGE6_NEW_ACCEPTANCE_FAMILIES` (5 new) = `STAGE6_ACCEPTANCE_FAMILIES`
    (18, the new frozen acceptance role) + `CONTRASTIVE_FAMILIES` (2) + `NATURAL_TRAIN_FAMILIES` (5)
    = `FAMILIES` (25, train/s6_dev role).
  - New disjoint name pools added for `s6_dev`/`s6_acceptance` (English + Chinese) so rows are never
    byte-identical to any Stage 4/5 split at the same seed.
  - `main()`/CLI updated: `--out-dir` now defaults to `data/stage6/`, splits renamed
    `s6_dev`/`s6_acceptance`, default seed changed to 6101 (was 5101) to avoid any accidental
    collision with Stage 5's seed space.
  - HONEST DOCUMENTED LIMITATION: the 13 inherited families' Stage 6 acceptance wording reuses
    Stage 5's pre-existing offset-6 template slot (all 8 slots on those unmodified family functions
    were already allocated across Stage 4/5) rather than genuinely new text. This slot is still
    never drawn by train/s6_dev at any seed, so it remains a valid held-out split for Stage 6's
    purposes, but it is NOT fresh text the way the 5 brand-new families' acceptance wording is.
    Will be stated plainly in `stage6-frozen-benchmark-results.md`.
- Generated the real `data/stage6/` dataset: `train.jsonl` (7930 rows, 25 families),
  `s6_dev.jsonl` (1069 rows, 25 families), `s6_acceptance.jsonl` (824 rows, 18 families),
  `generation-report.json`. 0 integrity errors, 0 value mismatches on all 3 splits.
- Built `s6_tests.py` (15 tests, all passing): family-set structure, StepLabel round-trip
  serialization, positive-training-signal coverage for all 3 new targets (specifically guards
  against the trivial-constant-head risk for `ambiguity_status`), new retry families'
  fail-then-succeed invariant, `fam_ambiguous_selection` never fabricates a resolved value,
  dataset integrity across fresh Stage 6 splits, and a hash-lock test for `s6_acceptance.jsonl`
  (regenerating from the committed seed must reproduce the on-disk file byte-for-byte).
- Re-ran `s4_tests.py` (8/8 PASS) and `s5_tests.py` (15/15 PASS) after all of the above -- confirms
  zero disturbance to Stage 4/5 frozen artifacts.

NEXT: build `s6_model.py` (LanguageHeadV2 consuming the 3 new targets via a shared hidden
projection, per Section 23's param-budget requirement -- document exact param split) and
`s6_trainer.py` (loss/masking for the 3 new parse-step-only targets, mirroring how
`parsed_output_types` is already masked in `s5_trainer.compute_losses_raw`). Then resume Part II's
remaining controlled sampling experiments (A/B/C/D/E) and the full gradient-probe sweep across all
12 Stage 5 checkpoints.

## Part III/IV: s6_model.py (LanguageHeadV2 + Architecture A/A+/A++/A+++) and s6_trainer.py

- `s6_model.py` forks `s5_model.py`. `LanguageHeadV2`: ONE shared trunk (Linear->GELU) + 4 TINY
  output layers (`parsed_types`, `ambiguity`, `missing_info`, `num_outputs`) -- Section 23
  compliance (shared projection across Language objectives, not bulky per-target MLP heads).
- Architecture A and A+ are reproduced with IDENTICAL recurrence/memory topology to
  `s5_model.ArchitectureA`/`ArchitectureAPlus` -- the ONLY change is `LanguageHeadV2` instead of
  `LanguageHead` (Part XIV Section 21: never change two things in the same comparison, so Stage 5's
  gradient-diagnostic conclusions about these two architectures remain valid evidence).
- Built A++ (`ArchitectureAPlusPlus`, Part IV, NEW): A+'s bidirectional shared-memory gate PLUS an
  EXPLICIT, narrowly-scoped `failure_feedback` path that reads ONLY the retry-state feature slice of
  `step_features` (`RETRY_FEATURE_SLICE`, derived directly from `s5_state`'s own constants, never a
  hardcoded guess) and feeds it into the language cell's next-step input as a THIRD channel alongside
  `text_context`/`shared_memory`. VERIFIED via `torch.autograd.grad`: the language loss's gradient
  w.r.t. `step_features` is NONZERO exactly on the retry-feature slice and EXACTLY ZERO everywhere
  else -- a genuine, isolable closed loop, not a generic leak, and not an alias of A+ (Section 21
  evidence, now a permanent regression test).
- Built A+++ (`ArchitectureAPlusPlusPlus`, Part IV, NEW): A++ + a low-rank FiLM-style
  (scale, shift) adapter conditioned on `shared_memory`, modulating the language hidden state right
  before `LanguageHeadV2` reads it. `adapter_stopgrad=True` by default (Part IV's "optional stop-
  gradient/low-rank isolation" clause) detaches the conditioning signal so the adapter cannot become
  a second gradient path into the memory-writer beyond what A++ already allows.
- Matched-budget param counts (vocab_size=200, Stage 5's own +-6%-of-300K convention): A=314,997,
  A+=296,197, A++=300,189 (tuned lang_hidden=106/exec_hidden=144), A+++=298,849 (tuned
  lang_hidden=106/exec_hidden=142/memory_dim=40) -- all 4 within [282,000, 318,000].
- `s6_trainer.py` forks `s5_trainer.py`: `Encoded`/`encode_row`/`pad_batch` carry the 3 new target
  ids; `compute_losses_raw` adds 3 new masked-at-parse-step losses (`ambiguity`, `missing_info`,
  `num_outputs`), reusing the EXACT SAME `parse_mask`/`parse_valid` `parsed_types` already needed
  (same "only one real label per episode" structural reason Stage 5's root-cause report already
  established). `gradient_diagnostics`'s `g_parse`/`g_exec` split updated: new `LANGUAGE_OWNED_LOSSES`
  module constant groups all 5 language-specialist-owned losses together (they all now flow through
  `LanguageHeadV2`'s shared trunk). `evaluate_step_accuracy` reports per-step accuracy for the 3 new
  heads the same way it already does for `parsed_types`. `ARCHITECTURES` no longer includes
  `Bplus`/`Cplus` (Part IV: "historical-only unless new evidence justifies revisiting" -- none has
  arisen; `s5_trainer.py` remains the authority for any B+/C+ regression re-run). `DATA_DIR`/
  `CKPT_DIR` repointed to `data/stage6`/`checkpoints/stage6`; tokenizer fit on `train`+`s6_dev` only.
- Smoke-trained all 4 architectures for 1 epoch on the full Stage 6 dataset (seed 17, CPU, ~13s/arch):
  all converge without error; after just 1 epoch, val step accuracy on the 3 new heads is already
  well above trivial-majority-class level (ambiguity ~0.967, missing_info ~0.96-1.0, num_outputs
  ~0.80-0.88) -- confirms the new targets carry a learnable signal, not a degenerate constant head.
  Smoke-test checkpoints deleted (not committed); `data/stage6/tokenizer.json` IS a real deliverable
  and was kept.
- Added 8 more tests to `s6_tests.py` (23/23 total passing): matched-param-budget check across all 4
  architectures, forward+backward smoke test, the `RETRY_FEATURE_SLICE` derivation check, the A++/A+++
  closed-loop gradient-isolation test (Section 21 evidence), and trainer-layer tests for
  `encode_row`/`compute_losses_raw`/`gradient_diagnostics` grouping/`evaluate_step_accuracy`.
- Re-ran `s4_tests.py` (8/8) and `s5_tests.py` (15/15) -- still zero disturbance to Stage 4/5.

NEXT: run the full 4-architecture x multi-seed training on `data/stage6/` for a real (not 1-epoch
smoke) number of epochs, log results, then build `s6_evaluator.py` (free-running acceptance metrics
for the new targets: ambiguity P/R, missing-info P/R, output-count exact-match) before any Frozen
Acceptance claim. Then resume Part II's remaining controlled sampling experiments and the full
gradient-probe sweep across checkpoints/seeds/architectures.

## Continuation directive (NLA M11/M23-UIR Stage 6): Priorities 0-5

A later session picked this journal up under a renewed "Stage 6 Continuation" directive whose explicit
focus was validating and stress-testing the Stage 6 build above (not adding new scope) via 5 ordered
priorities, each with a frozen deliverable under `reports/m23-uir/`. This entry condenses all 5;
full detail, tables, and raw numbers live in the linked reports.

### Priority 0 -- ambiguity metric audit (`stage6-ambiguity-metric-audit.md`)

- Formally re-examined the "ambiguity ~0.967" smoke-test number quoted above and found it **does not
  show real learning**: `fam_ambiguous` (the only family setting `ambiguity_status="ambiguous"` at the
  time) made up a small enough slice of the train distribution that a constant "always predict clear"
  baseline already scores ~0.967 raw accuracy. RETRACTED that smoke-test claim formally in the audit
  report; it should never again be cited as evidence of ambiguity learning.
- Built the dependency-free `s6_metrics.py` (`sklearn` confirmed NOT installed in the venv) with
  `balanced_accuracy`/`f1`/`pr_auc` computed from scratch, since raw accuracy on an imbalanced binary
  target is provably uninformative here.
- Measured: constant-"clear" baseline on `s6_dev` scores ambiguity balanced_accuracy=0.500/F1=0.0 (as
  expected for a trivial predictor); the UNWEIGHTED Stage 6 training run (epoch 8) is statistically
  IDENTICAL to that baseline (genuinely learned nothing); a class-weighted rerun (`use_class_weights`,
  new trainer option) reaches balanced_accuracy=0.6857/F1=0.5417, clearly beating the baseline.
- Fix carried forward into every later Stage 6 training run in this continuation:
  `use_class_weights=True` by default for all head losses, computed via inverse class frequency.
  Committed+pushed at `1ed7293`.

### Priority 1 -- multi-output integrity audit (`stage6-multi-output-integrity.md`)

- Audited `num_requested_outputs`'s label distribution: heavily skewed toward "1" in the original
  generation (most families request exactly one output). Rebalanced via `REBALANCE_WEIGHT` oversampling
  of the 2/3/4/overflow classes so all `train`/`s6_dev`/`s6_acceptance` splits now have a non-trivial
  spread across all 5 classes (1/2/3/4/overflow) -- see Key Results in later entries for exact counts.
- Verified via direct probing (n=1..5, hand-built episodes) that the num_outputs head can in principle
  represent every class correctly; a full 10-epoch class-weighted training run then showed real,
  non-trivial per-class F1 (1-->0.856, 2-->0.452, 3-->0.745, 4-->0.460, overflow-->0.531; overall
  multiclass accuracy 0.7445) -- confirms this is a genuinely learnable target once properly balanced
  and class-weighted, not another `ambiguity_status`-style collapse risk.
  Committed+pushed at `d409f42`.

### Priority 2 -- feedback-intervention tests (`stage6-feedback-intervention-tests.md`)

- Built `s6_feedback_intervention_test.py`: directly perturbs the retry-state feature slice mid-rollout
  and measures whether each architecture's output actually changes (a causal test of the A++/A+++
  "closed feedback loop" claim from Part III/IV above, going beyond the existing gradient-isolation
  proof to a genuine behavioral intervention).
- FOUND AND FIXED a bug in the test harness itself: the first-draft `run_three_step_probe` called
  `torch.manual_seed(SEED)` on every invocation, silently resetting the GLOBAL RNG and corrupting the
  outer multi-seed sweep's independence. Fixed by removing that call and re-seeding immediately before
  each architecture's own construction inside the loop.
- Results (immediate / 1-step-delayed sensitivity to the intervention): Architecture A is fully
  insensitive (0.0/0.0 in all conditions) -- the correct NEGATIVE CONTROL, since A has no
  failure-feedback path by construction. A+ is 0.0 immediate always, 0.015-0.166 delayed (its shared
  bidirectional memory only propagates the signal with a 1-step lag). A++ is immediately sensitive
  (0.051-0.344) as designed. A+++ is also immediately sensitive (0.053-0.127). Zero leakage mismatches
  found when cross-checking `RETRY_FEATURE_SLICE` against the dataset generator's own retry-feature
  values across all 8450 training rows.
  Committed+pushed at `bdcf688`.

### Priority 3 -- free-running evaluator (`stage6-evaluator.md`)

- Built `s6_evaluator.py`: a genuine free-running (not teacher-forced) episode simulator --
  `EpisodeSimulator` re-feeds the model's OWN previous-step predictions as the next step's input,
  mirroring exactly how a deployed agent would actually run. `score_episode()` compares the resulting
  trajectory's outputs against the gold `requested_outputs` (count/status/value match, NOT a strict
  type match -- see later Priority 5 analysis for why this scoring choice let a wrong-tool-type
  mispredicton pass as "exact match" when the wrong tool happened to produce the same numeric value).
- CAUGHT A REAL BUG during this priority: the original evaluator derived the goal count purely from
  non-"none" entries in `parsed_types`, which breaks `fam_output_count_overflow`'s gold design (that
  family's gold is to decline ALL outputs even though `parsed_types` still stores 4 real type names --
  see the Part III dataset docstring). FIXED by using the model's own `decoded_num_outputs` head as the
  count authority instead (OVERFLOW sentinel -> 0 goals). Proven correct via a deterministic-oracle
  test added to `s6_tests.py`.
- Oracle validation (scripted gold trajectories run back through the SAME evaluator): 1350/1350 (train
  subsample), 1139/1139 (`s6_dev`), 894/894 (`s6_acceptance`) all score exact_match=1.0000 -- the
  evaluator and the dataset generator agree perfectly when there is no model error in the loop, so any
  non-1.0 score on a real checkpoint is attributable to the model, not the harness.
  Committed+pushed at `c8e1f98`.

### Priority 4 -- full training + evaluation sweep (`stage6-full-training-results.md`)

- Trained the full 4-architecture x 3-seed (17/29/43) x 12-epoch, class-weighted sweep (12 checkpoints)
  on the Priority-1-rebalanced dataset, then ran `s6_evaluator.py` end-to-end on both `s6_dev` and the
  frozen `s6_acceptance` split.
- Headline: architecture choice barely moves aggregate exact-match (0.358-0.407 mean on `s6_dev`), but
  A+++ (explicit feedback + FiLM adapter) is the only one with consistently non-zero ambiguity F1
  across seeds and the lowest dropped-output rate -- the extra machinery pays off specifically on the
  behaviors it was designed for, not uniformly.
- Found (via isolated oracle check) that only 3/12 checkpoints showed ANY real `ambiguous_selection`
  signal on `s6_dev` (F1>0) and only 1/12 on `s6_acceptance` -- flagged as the top investigation target
  for the next priority, since `ambiguous_selection` is the only family whose gold label is genuinely
  (not trivially) "ambiguous".
- Ranked all 27 families by mean exact-match across the 12 models: hardest 5 were
  `tool_failure_recovery_retry` (.091), `four_output_request` (.095), `ambiguous_selection` (.114),
  `output_count_overflow` (.126), `multi_question` (.136) -- this ranking is what Priority 5 (below)
  was scoped to investigate and fix the worst 1-2 of.
  Committed+pushed at `0f0be92`.

### Priority 5 -- failure-driven iteration (`stage6-priority5-failure-driven-iteration.md`)

Took the two worst/most-informative failures from Priority 4's ranking and root-caused each with direct
`understand`-head probing (feeding hand-built strings straight through `EpisodeSimulator._step`) rather
than only looking at aggregate scores.

- **Fix #1 (`ambiguous_selection`)**: root cause was the same "2 fixed TRAIN phrasings, disjoint from
  `s6_dev`/`s6_acceptance`'s own 2-each phrasings" structural pattern every family inherited from
  Stage 4/5's 8-template-slot design -- too narrow a surface variety for the ambiguity head to learn the
  underlying SEMANTIC signal ("whichever makes sense") rather than memorizing. Fix: widened TRAIN's pool
  to 8 phrasings (2 previously-dead template slots + 4 new strings), `s6_dev`/`s6_acceptance` completely
  untouched. Result: ambiguity collapsed-model count (F1<0.05) dropped from 9/12 to 1/12 on `s6_dev`
  (11/12 to 3/12 on `s6_acceptance`); `ambiguous_selection` exact-match rose from .114 to .426 (later
  .260 after a further full retrain for Fix #2 below -- seed variance, not a regression; the underlying
  ambiguity-head metrics continued to improve in that later run, see the Priority 5 report Section 3).
- **Fix #2 (`tool_failure_recovery_retry` / `retry_gcd`)**: isolated-string probing proved the "wrong
  tool type" failure (predicting "subtract"/"add"/"multiply" instead of "lcm"/"gcd") was literal
  template memorization, not a binding/retry-logic bug -- even the bare, decoy-free "What is the LCM of
  29 and 21?" was misclassified on the Priority 4 checkpoint. The structurally near-identical
  `fam_retry_lcm_decoy_second` did NOT show this failure, because its train+dev templates all happen to
  place "LCM of A and B" at the start of the sentence, so its narrow memorization accidentally
  transferred. Applied the identical Fix #1 pattern (widen TRAIN to 8 phrasings, `s6_dev`/
  `s6_acceptance` untouched) to both families. Result: genuine (confirmed via re-probing) but partial
  improvement -- `tool_failure_recovery_retry` exact-match .091->.146 on `s6_dev` (6/12 models now score
  >=0.57, up from near-zero everywhere), `retry_gcd` .174->.217; the bare bare-string probe now decodes
  "lcm" correctly on every seed. Two specific `s6_dev`-only phrasings using never-trained vocabulary
  ("cancellations", "missing") still fail on several seeds -- documented as an open, NOT fully resolved,
  limitation rather than silently omitted.
- Added 2 new regression tests to `s6_tests.py` (38/38 passing, up from 36/36) locking in both fixes'
  phrasing-pool widths and confirming `s6_dev`/`s6_acceptance` text is byte-identical to pre-fix.
  `s4_tests.py` (8/8) and `s5_tests.py` (15/15) continue to pass unmodified throughout.
- Both dataset splits were regenerated twice (once per fix) with 0 integrity errors / 0 value mismatches
  each time, and the full 12-checkpoint sweep was retrained + re-evaluated from scratch after each fix
  (not just incrementally patched) so every reported number reflects the CURRENT code+data+checkpoints,
  not a stale snapshot.

NEXT (carried forward, not yet done): `multi_output_pair` is now the single hardest family (.000 mean
exact-match on `s6_dev` post-Priority-5) and was explicitly out of scope for Priority 5's two targeted
fixes -- a future priority should root-cause it the same way. The `tool_failure_recovery_retry`
residual-vocabulary gap (Fix #2, Section 2.4 of the Priority 5 report) is also a candidate follow-up.

### Housekeeping fix -- misplaced report path (pre-Flash preflight)

The 6 Priority 0-5 Stage 6 Continuation reports (`stage6-ambiguity-metric-audit.md`,
`stage6-multi-output-integrity.md`, `stage6-feedback-intervention-tests.md`, `stage6-evaluator.md`,
`stage6-full-training-results.md`, `stage6-priority5-failure-driven-iteration.md`) were accidentally
written to a stray top-level `/reports/m23-uir/` directory instead of this program's one and only
canonical reports location, `eaa-agent-platform-infrastructure/reports/m23-uir/` (the location every
other Stage 0-5 report already lives in, per `00-stage0-stage1-audit.md`'s path-redirection notice).
`git mv`'d all 6 files to the canonical path and removed the now-empty stray directory; verified no
other file referenced them by an absolute/relative path that the move would break (all existing
cross-references use bare filenames only). This fix is folded in ahead of the NLA M11 Flash Model
Development continuation below so Flash's own deliverables start from a consistent reports tree.

## NLA M11 Flash Model Development (continuation)

Designed, built, trained, and evaluated two new ~1M-trainable-parameter architectures (Flash-A:
1,134,438 params, width-only scale-up of `ArchitectureAPlusPlus`; Flash-A+: 1,143,002 params, width +
depth scale-up) in new files `flash_model.py`/`flash_trainer.py`/`flash_evaluator.py`/`flash_tests.py`
(zero existing Stage 4/5/6 files modified). Both reuse the EXISTING Stage 6 tokenizer/data pipeline
byte-for-byte (loaded, never refit) per the directive's tokenizer/encoder-artifact-compatibility
constraint. 4 real training runs (2 architectures x 2 seeds x 10 epochs, CPU-only) completed with
stable convergence; free-running evaluation against the frozen `s6_dev`/`s6_acceptance` splits found
**no clear improvement from the ~3.7x parameter increase** -- mean end-to-end exact match was
flat-to-slightly-lower than the 300K baseline, and Flash performed measurably WORSE on the two
families most clearly diagnosed as template-shape-memorization failures
(`tool_failure_recovery_retry`, `ambiguous_selection`), while `multi_output_pair` remained 0.000 EM at
both scales. This is an honestly-reported negative/null result that corroborates this program's
recurring hypothesis: these failures are primarily data/template-diversity problems, not raw-capacity
problems. Full results, per-family tables, and threats-to-validity discussion:
`reports/m23-uir/flash-architecture-design.md`, `flash-training-and-evaluation-results.md`,
`flash-consolidated-report.md` (status ledger against the directive's full required vocabulary,
including explicit "designed but not implemented" scope reduction for the full Phases A-F curriculum
and full semantic-parsing heads, which this session's CPU-only sandbox did not support attempting
superficially). 7 new regression tests (`flash_tests.py`, 7/7 passing); `s4_tests.py`/`s5_tests.py`/
`s6_tests.py` reconfirmed unaffected (8/8, 15/15, 38/38) both before and after this work.

NEXT (carried forward): root-cause `multi_output_pair` the same failure-driven way Priority 5
root-caused `ambiguous_selection`/`tool_failure_recovery_retry` -- still 0.000 EM at both 300K and
~1M scale, confirming it is a distinct, still-undiagnosed structural gap, not a capacity gap. A 3rd
Flash seed per architecture (matching Stage 6's 3-seed rigor) and a learning-rate retune for the
larger model are both flagged as not-yet-done in this continuation's reduced budget.
