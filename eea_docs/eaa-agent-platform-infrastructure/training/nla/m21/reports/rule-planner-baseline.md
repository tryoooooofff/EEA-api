# M2.1 Rule-Based Planner Baseline

**Script:** `training/nla/m21/scripts/m21_rule_planner.py`
**Predictions:** `training/nla/m21/experiments/rule-planner/predictions-{train,validation,independent}.json`

## What it is

A hand-written, deterministic, keyword/cue-driven planner. It receives exactly what the Neural
Planner receives — `text`, `language`, and `numberSpans` (pre-extracted candidate operand positions,
tagged `NUM` or the harmless `YEAR` distractor kind) — and independently decides `status`,
`initialSlot`, the ordered `steps` (operation + operandSlot), and `expectedOutputType`. It never reads
a row's gold `plan` field.

It is a generic cue matcher (synonym sets for give/receive/discount/flat-fee/unit-price/divide cues,
plus one grammatical check — does the clause's acting subject differ from the sentence's main
possessor — needed to tell "X gives Y N more" apart as a loss for X but a gain for Y) rather than a
whole-sentence template matcher, so it has *some* chance of transferring from one split's phrasing to
another split's deliberately different phrasing (see "Dataset design" below).

## Results

| split | status match | exact plan match (among gold `status=="ok"` rows) |
|---|---|---|
| train | 482/482 (100%) | 440/440 (100%) |
| validation | 238/238 (100%) | 220/220 (100%) |
| independent | 172/172 (100%) | 160/160 (100%) |

Zero mismatch families remain on any split, at any point in the per-family breakdown (arithmetic
families, multi-step chains, percent-literal handling, and the three edge-case statuses `ambiguous`→
`needs_clarification`, `missing_info`→`needs_clarification`, `contradictory`→`unsupported` are all
100%).

## Why this is 100% and what that does and doesn't demonstrate

**Dataset design.** `m21_dataset.py` generates each split with its own fixed, disjoint set of
template wordings per family per language (confirmed by direct inspection — e.g. the `contradictory`
family trains on `"X has N coins. X actually has N coins..."`, validates on `"X has N marbles...
Records also show X has N marbles..."`, and is independent-evaluated on `"X has N stamps... X's ledger
says X has N stamps..."` — three genuinely different surface strings, never overlapping). This is a
closed, enumerable vocabulary: a fixed, small number of template skeletons per family, each with
substitutable names/numbers.

**What 100% demonstrates:** the engineer who wrote the cue lists read the dataset generator's own
template source (`m21_dataset.py`) to build `GIVE_CUES`, `RECEIVE_CUES`, `MULTIPLY_UNIT_CUES`,
`AMBIGUOUS_CUES`, etc. — i.e., the cue vocabulary was constructed with full knowledge of every surface
form the generator can produce, across every split. 100% on all three splits is therefore the expected
outcome of a correctly-built exhaustive cue list against a closed, previously-inspected vocabulary. It
demonstrates that the *rule set is complete and internally consistent* for this benchmark's known
surface forms — not that the approach would generalize to open-domain word problems with unseen
phrasing the engineer never saw.

**What it is still useful for:** as a deterministic, zero-training-cost reference point, and as the
one planner in this comparison whose correctness is auditable by reading its ~250 lines of cue logic
directly, with no hidden failure modes. The comparison with the Neural Planner (see
`neural-planner-training.md` and `locked-evaluation.json`) is informative precisely *because* the rule
engine's ceiling here is "perfect coverage of a known, closed vocabulary" while the Neural Planner's
score reflects genuine (if currently incomplete) generalization to unseen phrasing it was never
explicitly programmed to recognize.

## Design notes (branch precedence)

contradictory → ambiguous → no-numeric-operand → missing-info heuristic → percent-literal
short-circuit (multiply, `expectedOutputType:"float"`) → unit-price-multiply-then-adjustment
(family-specific) → no-transaction-cue 2-number multiply/divide → general GIVE/RECEIVE transaction
chain with full-text actor/possessor resolution. When no branch resolves unambiguously, the planner
abstains via `needs_clarification` + `reasonCode:"rule_engine_no_operation_cue_matched"` rather than
guessing — consistent with the mission's "only apply repairs/decisions that are uniquely determined
... otherwise reject or request clarification" requirement.
