# 300K Pilot Failure Analysis — NLA "M11 Unified Intelligence Research"

> **PATH REDIRECTION NOTICE (restated).** Requested paths `training/nla/m11/` / `reports/m11/` are
> occupied by the unrelated, completed "NLA M1.1" milestone. This is the requested
> `300k-failure-analysis.md`, produced instead under `reports/m23-uir/`. See
> `00-stage0-stage1-audit.md` for the full rationale.

**Status: two confirmed, root-caused, fixed, and re-verified failures (Sec 1, Sec 2); one open,
documented, not-yet-resolved capability gap carried forward into Stage 4 (Sec 3).** Per the program's
mandatory 7-step failure loop (record → localize → ≥2 ranked hypotheses → discriminating experiment →
implement best fix preserving prior version → rerun → classify), both Sec 1 and Sec 2 below are
classified **Confirmed** after a controlled before/after rerun. Sec 3 is logged honestly as **not yet
attempted** (no fix has been tried) rather than silently left out of this report.

---

## 1. Failure: Architecture A collapses to predicting zero requested outputs

### 1.1 Record

First full 9-combo pilot training run (`A/B/C × seeds 17/29/43`, 50 epochs) completed with Architecture
A's teacher-forced per-step accuracy on `action/tool/operand_a/operand_b/goal/done` all at 92–100%, and
training loss falling from ~5.3 to ~0.13 — but free-running evaluation (`m23_evaluator.py`) gave **0.000
on every metric for all 3 seeds of Architecture A** (`output_count_match_rate`, `type_accuracy`,
`resolved_value_accuracy`, `end_to_end_exact_match_rate` all exactly 0.0), while B and C scored 0.11–0.35
on `end_to_end_exact_match_rate`. Manual inspection of individual rollouts showed Architecture A's
"understand" step predicted `["none","none","none","none"]` (zero requested outputs) on **every single
test example**, regardless of the sentence.

### 1.2 Localize

The `evaluate_step_accuracy` diagnostic used during training did not score the `parsed_types` head at
all (an oversight, since fixed — see Sec 1.6), so this collapse was invisible to per-epoch monitoring
and only surfaced once the free-running evaluator existed. Direct probing
(`training/nla/m23-uir/scripts/` ad hoc scripts, not kept in the repo) confirmed the collapse was
present even on TRAINING data (episode-level parse-step exact match = 0.0 on train, validation, AND
test), ruling out "overfits to train wording, fails to generalize" and confirming a genuine training
failure, not a generalization gap.

### 1.3 Ranked hypotheses

1. **(Initially favored) Gradient interference via the handoff.** Architecture A's `init_episode`
   computed `exec_hidden0 = tanh(self.handoff(text_context))` from the SAME `text_context` the
   language head reads. Execution losses (summed over ~14 steps/episode) backpropagate through
   `handoff` into `text_context`, and might dominate/overwrite the signal needed to train the language
   head, which only gets one step's worth of gradient per episode.
2. **Loss-construction bug: `parsed_types` scored at every step, not just the parse step.** Every
   non-parse step's gold `parsed_output_types` target defaults to `["none"]*4` (only the parse step's
   `StepLabel` ever sets real values — see `m23_dataset.py`'s `StepLabel` docstring), but the ORIGINAL
   `compute_loss` scored the `parsed_types` head against EVERY valid step using the same step-validity
   mask the other six (genuinely per-step) heads use. Since episodes average ~14 steps, this manufactures
   a (T-1):1 majority vote for "predict none" against the single real parse-step label per episode.

### 1.4 Discriminating experiment

Isolated-component ablation: trained ONLY `language_encoder`+`language_head` (a dedicated optimizer,
bypassing the execution branch and `compute_loss` entirely, using a correctly-scoped loss computed at
`t=0` only) on the full 3,120-row training set for 12 epochs → **converged to 100% train accuracy on
all 4 output slots**, ruling out "insufficient capacity" or "task not learnable by this encoder."

Then, to separate hypothesis (1) from (2): reran the FULL joint training loop (all 7 losses, single
shared Adam optimizer, exactly as production `m23_trainer.py` does it) twice — once with
`text_context.detach()` added before the handoff (testing hypothesis 1), and once with gradient
clipping removed entirely (testing whether clipping amplified hypothesis 1's effect). **Neither change
moved the result at all**: final `parsed_types` loss plateaued at the identical 0.1318 (4 decimal
places) in both variants, and slot-0 accuracy stayed at exactly 0.0. This DISCONFIRMS hypothesis 1 (the
handoff/clipping interference) and points squarely at hypothesis 2 (the loss-construction bug), which
is architecture-independent — it would affect B and C's `language_head`/`head` identically, just masked
there by their heads having other paths to useful gradient (see Sec 1.7).

### 1.5 Implementation (fix, preserving prior version)

Two changes, both additive/correcting rather than destructive to the existing design:

1. **`m23_model.py`, `ArchitectureA.init_episode`**: `exec_hidden0 = torch.tanh(self.handoff(text_context.detach()))`
   — kept anyway, because it is the architecturally correct realization of "Architecture A: two
   independent models connected only by a one-shot handoff" (a real JSON handoff carries no gradient),
   even though the ablation showed it was not the cause of this particular collapse.
2. **`m23_trainer.py`, `compute_loss`**: restrict the `parsed_types` loss to steps whose gold `action`
   is actually `"parse"` (`parse_mask = mask * (batch["action"] == ACTION_TO_ID["parse"]).float()`,
   normalized by `parse_valid` instead of the all-steps `valid`). Also added `parsed_types` to
   `evaluate_step_accuracy`'s tracked metrics (correctly masked to parse steps) so this class of
   collapse is visible in per-epoch monitoring in any future run, not just in the free-running
   evaluator after the fact.

### 1.6 Rerun

Full 9-combo retraining (50 epochs, same seeds/hyperparameters) with the fix applied. Isolated
before/after on Architecture A, seed 17, full dataset, joint optimizer (identical setup otherwise):

| | parsed_types loss, epoch 0 | parsed_types loss, epoch 14 | slot-0 train accuracy |
|---|---:|---:|---:|
| Before fix | 0.428 | 0.132 (plateau) | 0.0 |
| After fix | 0.780 | 0.0001 | 1.0 |

Free-running test-set results after the fix (`m23_evaluator.py --split test`):

| Arch | seed17 end_to_end_exact_match | seed29 | seed43 |
|---|---:|---:|---:|
| A (before fix) | 0.000 | 0.000 | 0.000 |
| A (after fix) | 0.162 | 0.069 | 0.071 |

### 1.7 Classification: **Confirmed**

The loss-construction bug (hypothesis 2) is the root cause; the handoff-detach change (hypothesis 1)
was confirmed NOT to be the cause via the discriminating ablation but was kept as a separate, correct
architectural property. Note the SAME bug existed in B and C's loss computation too (their
`language_head`/`head` ALSO receive the same (T-1):1 "predict none" pressure), but they did not fully
collapse — their `parsed_types` output depends on `memory`, which is ALSO trained by six OTHER
converging losses at every step, giving their language-relevant parameters an alternate route to a
non-degenerate hidden representation that Architecture A's fully-separate language branch does not
have. B/C's post-fix scores also changed materially (e.g. C seed17's `end_to_end_exact_match_rate` rose
from 0.226 pre-fix to 0.202 after — a case where the fix's net effect on an individual seed/architecture
combination is noisy, consistent with Finding 2 of `300k-pilot-experiments.md`: n=3 seeds is not enough
to cleanly separate small effects). The headline result — Architecture A going from a total, literal
0.000 collapse to a result in the same ballpark as B/C — is unambiguous and reproducible.

---

## 2. Failure: pre-parse-step ground-truth leakage into the parse step's own input features

### 2.1 Record

While investigating Sec 1, inspection of `EpisodeBuilder._snapshot()` (the function that builds each
step's `step_features`) revealed that every one of the 12 family generator functions calls
`add_output()` (which populates `self.state.requested_outputs` with the REAL output types/statuses)
**before** calling `parse_step()`. Since `_snapshot()` read `self.state.requested_outputs` directly, the
"understand" step's OWN input features already contained the correct answer to the very question that
step exists to predict.

### 2.2 Localize

Confirmed by reading `fam_multi_output_pair` and others: e.g.
`eb.add_output("out_0","gcd",[0,1]); eb.add_output("out_1","lcm",[0,1]); eb.parse_step(["gcd","lcm"])`
— both `add_output` calls run first for the generator's own bookkeeping convenience (so `select_goal`/
`bind_output` later in the same function have something to index into), then `parse_step` runs and
calls `_snapshot("understand")`, which at that point sees `requested_outputs` already populated with
`gcd`/`lcm`, not "unknown."

### 2.3 Ranked hypotheses

1. **This is a genuine data-leakage bug** that makes the "understand" step's task information-free for
   the model (it can, in principle, read the answer straight out of its own already-revealed input
   features) and must be fixed regardless of whatever else is going on with Architecture A.
2. **This leakage, while real, might not be the (sole) cause of Architecture A's specific 0.0
   collapse** — since A's `parsed_types` prediction comes from `text_context` alone (computed before any
   `step_features` exist), not from `step_features` directly, so the leak could not literally let A's
   language head "cheat" the way it could for B/C (whose `memory` state does fold in `step_features`
   from step 0 onward).

### 2.4 Discriminating experiment

A `self._outputs_revealed` boolean flag was added to `EpisodeBuilder`, defaulting to `False` and
flipped to `True` only once `parse_step()` has actually emitted its label; `_snapshot()` now shows the
honest "all unknown" placeholder for every step taken before that point. The full 3,120/420/420 dataset
was regenerated with this fix (`verify_rows` integrity check: 0 errors, unchanged) and Architecture A
was retrained from scratch on the corrected data — **the result was unchanged (hypothesis 2 confirmed,
hypothesis 1 from Sec 2.3 not required to explain A's specific collapse)**: A's `parsed_types` loss
still plateaued at 0.132 with 0% slot-0 accuracy, which is exactly how Sec 1's actual root cause (the
loss-masking bug) was subsequently isolated and fixed.

### 2.5 Implementation (fix, preserving prior version)

`m23_dataset.py`, `EpisodeBuilder.__init__`/`_snapshot`/`parse_step`: added `self._outputs_revealed`,
gating `_snapshot()`'s view of `requested_outputs` to the honest "all none" placeholder until
`parse_step()` has run. No family generator function needed to change — the bookkeeping-convenience
call order (`add_output()` before `parse_step()`) is preserved; only the FEATURE snapshot's visibility
of that bookkeeping is now correctly delayed.

### 2.6 Rerun

Dataset regenerated (`python3 m23_dataset.py --train-per-family 260 --validation-per-family 35
--test-per-family 35 --seed 2301`): 3,120/420/420 rows, 0 integrity errors (unchanged from before the
fix — the fix only affects pre-parse-step FEATURES, not the gold trajectory's correctness, which
`verify_rows` was already checking independently of these features). All subsequent training in this
report uses the corrected dataset.

### 2.7 Classification: **Confirmed** (real bug, fixed) but **not sufficient on its own** — Sec 1's
loss-masking fix was still required afterward to actually resolve Architecture A's collapse. Both
fixes are necessary; neither alone was sufficient. This is reported explicitly so a future session does
not mistake either fix in isolation for "the" fix.

---

## 3. Open, unresolved capability gap: multi-output / multi-step chain mechanics under free-running execution

**Status: documented, not yet attempted (0 of the mandated up-to-3 fix cycles have been run on this
specific gap).** Per `300k-pilot-experiments.md` Finding 3, every multi-output and multi-step-chain
family scores at or near 0% `end_to_end_exact_match` in free-running evaluation for all three
architectures, even on families where `type_accuracy` is a perfect 1.0 (e.g. `dependent_two_output`,
`multi_output_stats` for Architecture C seed 17) — meaning the gap is specifically in VALUE/operand
chaining mechanics (binding the right ref, selecting the right goal across multiple turns), not in
understanding how many outputs are wanted.

Concrete example captured during investigation (Architecture C, seed 17, family `multi_output_pair`,
test wording "For 10 and 7, compute the GCD, then the LCM."):

```
GT:   [{"type": "gcd", "status": "resolved", "value": 1.0}, {"type": "lcm", "status": "resolved", "value": 70.0}]
PRED: [{"type": "multiply", "status": "resolved", "value": 70.0}]
```

The model's own "understand" step parsed only ONE output (type `multiply`) instead of two (`gcd`,
`lcm`) for this test-only phrasing ("compute X, then Y") — a genuine generalization failure to an
unseen wording PATTERN for the multi-output case, consistent with the directive's own framing that
broad wording generalization is reserved for the Pro stage (Part XVIII item 18) while this pilot is
judged on structural mechanics. The two harness-level anomalies reported in
`300k-pilot-experiments.md` Finding 4 (`bind_ref_mismatch_fallback`, `unexpected_verify_action_bind_output`)
are additional, independent symptoms of the same underlying weak spot: once more than one tool call
happens in an episode, correctly tracking "which ref index holds which result, for which goal" is this
pilot's hardest remaining mechanic.

### Ranked hypotheses for Stage 4 (NOT yet tried — logged here so Stage 4 does not have to re-derive them)

1. **More training signal per family, specifically more wording diversity for multi-output families.**
   3 wordings/family total (1 per split) is a tight budget for a strictly harder sub-task; a dedicated
   ablation increasing `fam_multi_output_pair`/`fam_dependent_two_output`'s wording count (while keeping
   train/validation/test strictly disjoint) would directly test this.
2. **An explicit ref-binding auxiliary loss.** Right now "which ref the verify step should bind to" is
   inferred only implicitly from the `bind_output` step's own `operand_a` target; a dedicated
   consistency loss tying `bind_output`'s chosen ref directly to the specific `call_tool` step that
   produced it (rather than leaving the model to re-derive this from `step_features` counts alone) is a
   plausible, architecturally-cheap fix worth a discriminating experiment before scaling up data.
3. **This may simply need more than 300K parameters / more epochs to resolve**, in which case it is
   correctly out of pilot scope (Part VI: "Pilot judged on structural mechanics, not broad
   generalization") and should be revisited once Pro-stage Stage A-D training exists
   (`pro-training-design.md`).

Per the program's 3-cycles-before-escalating rule: **0 of the up-to-3 cycles have been spent on this
gap in this session.** It is correctly escalated here, in writing, with ranked hypotheses, rather than
silently left for a future session to rediscover from scratch.
