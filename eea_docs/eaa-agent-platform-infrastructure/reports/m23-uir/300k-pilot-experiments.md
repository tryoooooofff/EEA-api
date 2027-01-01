# 300K Pilot Experiments — NLA "M11 Unified Intelligence Research"

> **PATH REDIRECTION NOTICE (restated).** Requested paths `training/nla/m11/` / `reports/m11/` are
> occupied by the unrelated, completed "NLA M1.1" milestone. This is the requested
> `300k-pilot-experiments.md`, produced instead under `reports/m23-uir/` /
> `training/nla/m23-uir/`. See `00-stage0-stage1-audit.md` for the full rationale.

**Status: Completed.** All three candidate architectures trained (3 seeds each), evaluated both
teacher-forced (diagnostic) and free-running (the real pilot acceptance test), with one confirmed and
fixed implementation bug documented in full in `300k-failure-analysis.md` (read that report alongside
this one — the numbers below are POST-fix, i.e. from the final, correct training runs).

## 1. Hardware (Stage 0, re-verified this session)

```
$ nproc                               -> 2
$ free -h                             -> 3.8Gi total RAM
$ which nvidia-smi ; echo $?          -> not found, exit 1
$ python3 -c "import torch; print(torch.cuda.is_available())"  -> False
```
CPU-only confirmed directly (not merely inferred) via `torch.cuda.is_available()` and `nvidia-smi`'s
absence. All training/evaluation below ran on this 2-vCPU/3.8GiB box with no GPU.

## 2. Dataset

`training/nla/m23-uir/scripts/m23_dataset.py`, generated with
`--train-per-family 260 --validation-per-family 35 --test-per-family 35 --seed 2301`:

| Split | Rows | Families | Per-family | Integrity errors |
|---|---:|---:|---:|---:|
| train | 3,120 | 12 | 260 | 0 |
| validation | 420 | 12 | 35 | 0 |
| test | 420 | 12 | 35 | 0 |

Satisfies the anti-shortcut guardrail (Part XI §20: ≥3,000/≥400/≥400). Integrity = `verify_rows()`
independently replaying every tool call in every row against the row's own `known_values` and checking
every bound output's value — 0 errors on all three splits (`generation-report.json` in the same dir).

**Families (12):** `single_step_en`, `single_step_zh`, `two_step_chain`, `three_step_chain`,
`four_step_chain`, `multi_output_stats` (mean/median/range of 5 numbers), `multi_output_pair`
(gcd+lcm), `multi_question` (two independent arithmetic asks in one sentence), `dependent_two_output`
(second output reuses the first's result), `ambiguous` (deliberately unanswerable — correct behavior
is `mark_unresolved`, never fabricate), `tool_failure_recovery` (a division by zero the model must
observe and replan around), `mixed_language` (ZH+EN in one sentence). Each family has 3 disjoint
wordings (train-only / validation-only / test-only) and disjoint name pools per split — a test-split
sentence's phrasing and names never appear in training data.

**Tokenizer:** fit on all three splits' raw text (not labels) — 234 tokens, `d_model=48`. See
`unified-architecture-design.md` Sec 2/3 for why (a documented pilot-scale deviation from strict
train-only fitting).

## 3. Training configuration

`training/nla/m23-uir/scripts/m23_trainer.py`:

- Teacher-forced trajectory imitation (Part VI item 11): every step is fed GROUND-TRUTH state-so-far
  (never the model's own prior predictions), scored against the ground-truth action via summed
  cross-entropy across 7 heads (`action, tool, operand_a, operand_b, goal, done, parsed_types`).
- Optimizer: Adam, `lr=2e-3`, gradient-norm clipping at 5.0, batch size 32, **50 epochs**, 3 seeds per
  architecture (`17, 29, 43` — matching the existing `m21`/`m22` seed convention).
- Command used for the final (post-fix) run:
  ```
  python3 m23_trainer.py --epochs 50 --batch-size 32 --seeds 17,29,43 --archs A,B,C
  ```
- **Measured throughput (this hardware):** A ≈ 4.0–4.6 s/epoch, B ≈ 4.7–5.6 s/epoch, C ≈ 4.5–5.5
  s/epoch (3,120 training rows, batch 32, ≈98 batches/epoch). A full 9-combo (3 arch × 3 seed) 50-epoch
  run completes in **≈35–40 minutes wall-clock** on this 2-vCPU box.
- **Checkpoint size:** ≈3.5 MB each (model + Adam optimizer state + full per-epoch history + tokenizer
  vocabulary, so any checkpoint is independently re-verifiable without re-running the trainer).
  Combined pilot checkpoint directory: 55 MB for all 9 checkpoints + logs.

## 4. Two evaluation regimes (deliberately kept separate)

1. **Teacher-forced per-step accuracy** (`m23_trainer.evaluate_step_accuracy`) — diagnostic only. The
   model is fed ground-truth state at every step; this can look excellent while masking total inability
   to drive its own state end-to-end (exactly PlannerV1/V2's failure mode per the Stage 1 audit).
2. **Free-running episode-level simulation** (`m23_evaluator.py`) — the REAL pilot acceptance test. The
   model's own predictions determine state and control flow throughout; numbers only ever come from
   the real tool registry called on the model's own chosen operands. See
   `unified-architecture-design.md` Sec 6 for the exact scripted-outer/model-decided-inner control
   loop. Command: `python3 m23_evaluator.py --split test --archs A,B,C --seeds 17,29,43`.

## 5. Results — teacher-forced (final epoch, validation split)

| Arch | Seed | action | tool | operand_a | operand_b | goal | done | parsed_types |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | 17 | 1.000 | 0.980 | 1.000 | 1.000 | 0.993 | 1.000 | 0.524 |
| A | 29 | 1.000 | 0.997 | 1.000 | 1.000 | 1.000 | 1.000 | 0.421 |
| A | 43 | 1.000 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 | 0.602 |
| B | 17 | 0.991 | 0.922 | 0.923 | 0.982 | 1.000 | 1.000 | 0.512 |
| B | 29 | 0.984 | 0.943 | 0.952 | 0.975 | 0.961 | 0.991 | 0.636 |
| B | 43 | 0.982 | 0.911 | 0.939 | 0.991 | 0.948 | 1.000 | 0.360 |
| C | 17 | 1.000 | 0.926 | 0.931 | 0.998 | 0.971 | 1.000 | 0.398 |
| C | 29 | 0.982 | 0.894 | 0.927 | 0.982 | 0.972 | 1.000 | 0.388 |
| C | 43 | 0.991 | 0.912 | 0.942 | 1.000 | 0.978 | 1.000 | 0.495 |

Six of the seven heads converge to 92–100% for all three architectures — the state-conditioned heads
(action/tool/operand/goal/done) are easy once the correct per-output status/type is already reflected
in `step_features` (which it is, truthfully, for every step AFTER the parse step — see
`300k-failure-analysis.md` Sec 1 for why the parse step itself must NOT get this information). The
`parsed_types` column (episode-exact match across all 4 output slots, scored ONLY at the actual parse
step) is substantially harder and lower everywhere (36–64%) — this is the genuine "can you understand
the sentence" task, and teacher forcing cannot make it easier than it is.

## 6. Results — free-running, test split (the real pilot metric)

| Arch | Seed | output_count_match | type_accuracy | resolved_value_accuracy | **end_to_end_exact_match** |
|---|---|---:|---:|---:|---:|
| A | 17 | 0.650 | 0.604 | 0.243 | 0.162 |
| A | 29 | 0.583 | 0.559 | 0.236 | 0.069 |
| A | 43 | 0.657 | 0.655 | 0.297 | 0.071 |
| B | 17 | 0.550 | 0.327 | 0.176 | 0.174 |
| B | 29 | 0.667 | 0.596 | 0.281 | 0.055 |
| B | 43 | 0.633 | 0.562 | 0.256 | 0.100 |
| C | 17 | 0.457 | 0.418 | 0.221 | 0.202 |
| C | 29 | 0.667 | 0.650 | 0.277 | 0.131 |
| C | 43 | 0.648 | 0.511 | 0.290 | 0.081 |

**Mean ± population-stdev across seeds:**

| Arch | output_count_match | type_accuracy | resolved_value_accuracy | end_to_end_exact_match |
|---|---|---|---|---|
| A | 0.630 ± 0.033 | 0.606 ± 0.039 | 0.258 ± 0.027 | 0.101 ± 0.043 |
| B | 0.617 ± 0.049 | 0.495 ± 0.120 | 0.238 ± 0.045 | 0.110 ± 0.049 |
| C | 0.590 ± 0.095 | 0.526 ± 0.095 | 0.262 ± 0.030 | 0.138 ± 0.050 |

**Finding 1 — large teacher-forced/free-running gap, all three architectures.** Teacher-forced
per-step accuracy of 92–100% on five of seven heads collapses to 10–20% END-TO-END exact-match once
the model must drive its own state. This is the SAME qualitative failure mode the Stage 1 audit found
in PlannerV1/V2 (looked fine on narrow metrics, ~1.5/10 on real multi-request use), now reproduced and
QUANTIFIED under controlled conditions in a brand-new architecture family. This is the pilot's single
most important structural finding: **compounding error under free-running execution, not raw per-step
classification difficulty, is the dominant failure mode this whole program exists to fix**, and it is
not yet solved by any of the three candidates at 300K/pilot scale.

**Finding 2 — no architecture shows a statistically clear advantage at this scale.** Across-seed
standard deviation (0.043–0.050 on end-to-end exact match) is comparable to or larger than the
between-architecture mean differences (0.101 vs 0.110 vs 0.138). C has the highest mean but also one of
the smaller samples of variation types; B shows the largest variance on `type_accuracy` (±0.120,
driven by seed 17's 0.327 outlier). **Verdict: Inconclusive at n=3 seeds** — more seeds/trials (Stage 4
scope) are needed before any architecture can be declared the pilot winner. This is an honest,
reportable pilot outcome, not a failure to produce a result.

**Finding 3 — per-family breakdown reveals WHERE the gap lives** (example: Architecture C, seed 17,
the single best end-to-end run):

| Family | output_count_match | type_accuracy | end_to_end_exact_match |
|---|---:|---:|---:|
| single_step_en | 1.000 | 0.886 | **0.886** |
| single_step_zh | 1.000 | 0.543 | **0.543** |
| ambiguous | 1.000 | 0.000 | **1.000** (status-only match; see note) |
| multi_output_stats | 0.000 | 1.000 | 0.000 |
| four_step_chain | 1.000 | 1.000 | 0.000 |
| three_step_chain | 1.000 | 0.000 | 0.000 |
| two_step_chain | 0.000 | 0.000 | 0.000 |
| dependent_two_output | 0.000 | 1.000 | 0.000 |
| multi_output_pair | 0.000 | 0.000 | 0.000 |
| multi_question | 0.000 | 0.000 | 0.000 |
| tool_failure_recovery | 0.000 | 0.000 | 0.000 |
| mixed_language | 0.486 | 0.000 | 0.000 |

Single-output families succeed at a believable, non-trivial rate (88.6% EN, 54.3% ZH), confirming the
harness and models are not fundamentally broken. Every multi-output and multi-step-chain family is at
or near 0% end-to-end exact match on the DISJOINT test wording, even when `type_accuracy` is perfect
(e.g. `dependent_two_output`, `multi_output_stats`) — meaning the failure there is in VALUE/operand
mechanics (chaining a prior tool result forward, or binding to the right ref), not in understanding how
many outputs are wanted. (`ambiguous`'s 1.000 is a degenerate case: the family's one expected output is
always `unresolved` with no value, and `type_accuracy` is scored against a type string that the
ambiguous case does not meaningfully have — see `300k-failure-analysis.md` Sec 2 for why this one
family's 100% should not be over-read as success.)

**Finding 4 — harness-level anomaly rates are real diagnostic signal, not implementation noise.** The
dominant anomalies recorded for C seed 17 were `bind_ref_mismatch_fallback` (122 of 420 episodes — the
model's verify-step `operand_a` pointed at a ref table slot that did not hold the just-computed tool
result, so the harness fell back to the computed value rather than fabricating one) and
`unexpected_verify_action_bind_output` (35 — the model tried to bind AFTER a failed tool call; the
harness refused and marked the goal unresolved instead, per Part V's "never fabricate a result").
Both are logged, not silently patched over, and both point at the SAME underlying issue as Finding 3:
operand/ref bookkeeping across multiple tool calls is this pilot's weakest mechanic.

## 7. Acceptance against Phase 2 gate criteria (Part VII)

Phase 2 (Pro Model) requires, among other things: "state preserves all outputs," "≥1 integrated arch
beats independent-module baseline on fresh data," "no critical defects." Current status:

- State preserves multiple outputs in principle (schema supports it, `output_count_match` is
  non-trivially >0 for every architecture) but is **not reliably preserved end-to-end** (Finding 1/3).
- No architecture (B or C) clearly beats the independent baseline (A) on fresh test data at n=3 seeds
  (Finding 2) — **gate NOT met**.
- No critical (silently-fabricating) defects found in this run, but two were found and fixed during
  development (`300k-failure-analysis.md`), and the multi-output/chain mechanics gap (Finding 3) is a
  known, unresolved, non-critical defect.

**Conclusion: Phase 2 Pro-readiness gate is NOT yet met.** Per Part VII, the next required step is
failure-driven iteration (Stage 4) on the multi-output/chain mechanics gap specifically — see
`300k-failure-analysis.md` Sec 3 for the ranked hypotheses on what to try next, and
`pro-training-design.md` for why the Pro architecture work is still worth designing now
(Designed-but-not-implemented) even though the pilot gate itself is open.
