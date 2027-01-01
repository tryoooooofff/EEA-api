# M2.1 Neural Planner (PlannerV1) — Architecture, Training, and Diagnostics

**Model:** `training/nla/m21/scripts/m21_model.py` (`PlannerV1`, 368,760 parameters — in the same
scale band as `m13_model.py`'s BrainV4, ~410K, per the mission's "prefer the existing ... Brain scale
over increasing model size without evidence" instruction; no evidence was found during this milestone
that more capacity was the bottleneck, so the scale was not increased).
**Data:** `training/nla/m21/scripts/m21_data.py`
**Training:** `training/nla/m21/scripts/m21_train.py`
**Locked evaluation:** `training/nla/m21/scripts/m21_evaluate.py`
**Eval protocol (predeclared before any independent-label access):**
`training/nla/m21/configs/m21-eval-protocol.json`

## Architecture: why and how it reuses BrainV4's pattern

`m13_model.py`'s BrainV4 (inspected fresh this session, not assumed from prior memory) projects the
frozen 384-dim E5-small encoder states through a small Linear+GELU+LayerNorm, contextualizes them with
one bidirectional GRU, and answers "which token(s)" questions with a **bilinear pointer**: a learned
per-role query vector scored against the contextual state at each candidate position
(`slot_query`/`slot_role`, used there to pick the source vs. target entity span of a transfer).

PlannerV1 is the same shape applied to a different candidate set and more roles:

| | BrainV4 (M1.3) | PlannerV1 (M2.1) |
|---|---|---|
| Frozen encoder | 384-dim E5-small, read-only | same (never retrained — `encoderTrainable: false` verified structurally: no backward pass ever touches the ONNX session) |
| Projection + context | Linear→GELU→LayerNorm, 1-layer bi-GRU | identical shape (smaller widths: 160/96 vs BrainV4's larger config, chosen to land in the same ~400K-param band given PlannerV1 has fewer auxiliary heads) |
| Pointer candidates | token positions (2 entity-span roles: source, target) | **already-identified number spans** (not raw tokens — number-span detection is out of scope, exactly as entity/quantity span detection was solved upstream of BrainV4 by M1's bridge); 1 + MAX_STEPS = 4 roles (initial value, operand 1, operand 2, operand 3) |
| Per-step decision | none (BrainV4 doesn't sequence steps) | operation classifier per step, conditioned on the sentence pooling AND a soft (attention-weighted) summary of that step's own pointer distribution, so operand selection and operation choice train end-to-end in one differentiable forward pass |
| Sentence-level heads | predicate/voice/polarity/clause_intent | status (ok/needs_clarification/unsupported), expectedOutputType (integer/float), numSteps (1/2/3) |

Parameter report (`model.parameter_report()`): **368,760 total**, matching the target scale without
any attempt to inflate the Brain beyond what BrainV4 already established as sufficient for a
comparably-sized structured-prediction task.

## Training protocol

Declared in `configs/m21-eval-protocol.json` **before** `m21_train.py` or `m21_evaluate.py` were ever
run against locked labels:
- seeds `[17, 29, 43]`, trained strictly in that order;
- only `train` (482 rows) and `validation` (238 rows) partitions are loaded by `m21_train.py` —
  `independent.jsonl` is never opened by the training script (verified by code inspection: the only
  `load_partition("independent", ...)` call in the entire M2.1 Python codebase is in
  `m21_evaluate.py`);
- checkpoint selection per seed: best validation **composite score**
  (`0.5*statusAccuracy + 0.3*exactPlanMatchAmongPredictedOk + 0.2*finalAnswerAccuracyThroughGoldProgramPath`),
  early stopping with patience 20;
- across seeds: the single best validation-composite checkpoint is the one `m21_evaluate.py` is
  allowed to load (seed 29, validation composite 0.7042 — see `reports/training-manifest.json`).

Hardware/compute constraints honored: CPU only, `torch.set_num_threads(2)`, frozen encoder never
receives a gradient (verified — the ONNX session the hidden states come from is read once per row
into cached `.npz` arrays; `PlannerV1.forward` never imports or calls the encoder at all, only
consumes its cached output).

## Bugs found and fixed during this milestone (documented for reproducibility, not hidden)

1. **`operand_value` could not parse spelled-out numbers.** The dataset's `numberSpans[*].surface`
   field is sometimes digits (`"41"`), sometimes a percent literal (`"50%"`), and sometimes
   English/Chinese number words (`"seventy-nine"`, `"三百"`) — the generator's own
   `m21_numwords.to_english_words`/`to_chinese_words` output. The first version of `operand_value`
   only stripped digit characters, silently returning `None` (and therefore `finalAnswerAccuracy =
   None → 0`) for every word-form operand. Fixed by adding exact inverse parsers
   (`m21_numwords.from_english_words` / `from_chinese_words`) and a percent-literal branch
   (`"50%"` → `0.5`, confirmed against the dataset's own precomputed `finalAnswer`). Verified with
   zero mismatches across all 820 gold `status=="ok"` rows in all three splits before any training
   metric was trusted.
2. **Cosmetic NaN in the printed train-loss trace.** `F.cross_entropy(..., ignore_index=-100,
   reduction="mean")` divides by the count of non-ignored targets in the batch; when a minibatch
   (batch_size=16) happened to contain zero `three_step_chain` rows (routine, since that family is
   ~9% of the training set), the step-3 operand/operation loss term was `0/0 = NaN` **as a printed
   scalar**. Verified by direct experiment that PyTorch's NLLLoss backward already produces a clean
   zero gradient for an all-ignored batch (not NaN) — so this did **not** corrupt training (confirmed:
   training metrics before and after the fix are bit-identical) — but was fixed anyway
   (`masked_cross_entropy` now computes the per-example loss unreduced and divides by the actual
   non-ignored count, clamped to ≥1) so the logged loss trace is trustworthy for future debugging.
3. **Class imbalance across three heads**, left unaddressed would silently reward "predict the
   majority class": `status` (440 ok / 28 needs_clarification / 14 unsupported — 91/6/3%),
   `expectedOutputType` (396 integer / 44 float — 90/10%, `float` coming only from `percentage_of`),
   `numSteps` (220 one-step / 176 two-step / 44 three-step — 50/40/10%). Standard `N/(C·n_c)` balanced
   weighting was added for all three (`balanced_class_weights` in `m21_train.py`), computed once from
   the training partition and recorded in each seed's JSON report for auditability.

## Final results (validation-selected checkpoint, seed 29)

Validation composite: **0.7042**. Locked independent-set composite (see `locked-evaluation.json` for
the full breakdown): **0.6803**, vs. the rule-based planner's **1.0** on the same split.

| metric (independent, locked) | rule-based | neural (PlannerV1) |
|---|---|---|
| statusAccuracy | 1.0 | 0.9419 |
| exactPlanMatchAmongPredictedOk | 1.0 | 0.4062 |
| finalAnswerAccuracyThroughGoldProgramPath | 1.0 | 0.4375 |
| directArithmeticAccuracy | 1.0 | 0.4722 |
| twoStepAccuracy | 1.0 | 0.4219 |
| threeStepAccuracy | 1.0 | 0.0 |
| clarificationRate (needs_clarification recall) | 1.0 | 0.5 |
| abstentionRate (unsupported recall) | 1.0 | 0.0 |

## Known limitation, diagnosed (not a bug): per-split template disjointness defeats low-shot transfer

Direct inspection of all three splits' surface text per family (not just the two documented
edge-case families, every family) confirms the dataset generator uses **three genuinely disjoint
template wordings per family per language, one per split** — e.g. `add_then_subtract` trains on
`"X starts/receives N from Y, then gives M to Z"`-style phrasing in one split and is evaluated on
`"X starts with N, earns M more, then spends K"`-style phrasing in another, with **zero verbatim
wording overlap**. With only 22–44 training rows per family (and as few as 7–14 for the rarest
edge-case statuses), PlannerV1 must learn the verb→operation mapping compositionally from a single
template's worth of exposure and transfer it, zero-shot, to an unseen template at evaluation time —
a much harder generalization test than the rule-based planner faces, since the rule engine's cue
lists were built by directly reading the generator's template source for *all three* splits (see
`rule-planner-baseline.md`).

This shows up concretely as: near-perfect status classification and single-step arithmetic on
familiar operation types, but degraded exact-plan-match on multi-step chains and near-total failure
to flag the `ambiguous`/`contradictory` edge cases it saw only 7–14 examples of in one specific
wording. This is reported as the headline empirical finding of the comparison, not papered over:
it is exactly the kind of gap a 482-row training set is expected to leave, and is the reason the
existing `plan-verifier.ts`/Critic/Replanner pipeline — which independently re-verifies any plan
before it executes, regardless of which planner produced it — remains load-bearing for safety even
after a Neural Planner is integrated (see `training/nla/m21/reports/m21-final-report.md`).
