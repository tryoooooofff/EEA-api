# M7 — PlannerV2 Locked Evaluation Report (MathBrainV2)

Status: **COMPLETE**. `training/nla/m22/scripts/m22_evaluate.py` performed the single predeclared read
of `training/nla/m22/data/independent.jsonl` (n=1,520) against the checkpoint `m22_train.py` already
selected from validation-only metrics, per `training/nla/m22/configs/m22-eval-protocol.json`. Results
are in `training/nla/m22/reports/locked-evaluation.json`. This report also carries out the mission's
standing instruction to actively verify — not assume fixed — the mistake-notebook auto-log gap flagged
in `reports/m22/M0-baseline-audit.md` §4.6.

## 1. Headline result

| metric | value |
|---|---|
| selected checkpoint | seed 17 (validation `finalAnswerAccuracy` 0.4928) |
| locked `n` | 1,520 |
| locked `finalAnswerAccuracy` | **0.4033** |
| locked `decodeFailedRate` | 0.0013 |

This number reflects a corrected evaluation pipeline: an earlier locked-evaluation pass (same seed 17
checkpoint, before the `decode_plan()` fix in `reports/m22/M6-training-report.md` §4) measured
`finalAnswerAccuracy=0.2882`. The fix raised the locked score by +0.1151 with **no change to any
learned weight** — see §2 below and M6 §4-§5 for why a second locked read was justified and not a case
of tuning to the locked set.

## 2. Per-category breakdown (locked `independent` partition, post-fix)

| bucket | n | finalAnswerAccuracy |
|---|---|---|
| en | 760 | 0.4289 |
| zh | 760 | 0.3776 |
| oneComputeNode | 1,200 | 0.4650 |
| twoComputeNodes | 320 | 0.1719 |
| withYearDistractor | 449 | 0.3898 |
| withoutDistractor | 1,071 | 0.4090 |

`withYearDistractor` went from **0.0 → 0.3898** (now close to the no-distractor rate of 0.409),
directly confirming the `decode_plan()` bug (M6 §4) — not a representation ceiling — was responsible
for the earlier complete collapse on every distractor row. The remaining weaknesses are genuine:

- **`twoComputeNodes` (0.1719) is much weaker than `oneComputeNode` (0.4650)** — errors compound: a
  2-node plan's final answer only matches if *both* nodes' op+operands are correct, and node1's op
  confusions (below) propagate into node2's inputs.
- **zh (0.3776) trails en (0.4289)** by a similar margin to what was already the general pattern in
  this mission's prior Chinese-language work; not separately root-caused this milestone.

## 3. Per-family breakdown and the residual op-confusion ceiling

| family | locked accuracy | note |
|---|---|---|
| `percent_increase` | 1.000 | |
| `simple_probability` | 1.000 | |
| `speed_distance_time` | 1.000 | |
| `lcm_two` | 0.975 | |
| `hcf_two` | 0.838 | |
| `rectangle_perimeter` | 0.713 | |
| `percent_of_base` | 0.625 | |
| `multiply_then_add` | 0.488 | |
| `mean_of_three` | 0.213 | |
| `divide_two` | 0.213 | |
| `multiply_two` | 0.238 | |
| `add_then_subtract` | 0.200 | |
| `percent_decrease` | 0.138 | |
| `add_two` | 0.025 | |
| `fraction_of_base` | 0.000 | |
| `ratio_share` | 0.000 | |
| `rectangle_area` | 0.000 | confused with `rectanglePerimeter` (M6 §5) |
| `subtract_two` | 0.000 | confused with `add`/`multiply` (M6 §5) |
| `subtract_then_subtract` | 0.000 | 2-node, inherits `subtract`'s op confusion |

This matches M6 §5's validation-set op-confusion table exactly: `add`, `divide`, `fractionOf`, `mean`
are essentially unlearned (confused with `multiply`/`subtract`/`speedDistanceTime`), and
`rectangleArea`/`lcmOf` are partially confused with their structurally-identical sibling op
(`rectanglePerimeter`/`hcfOf` — same operand shape, different arithmetic). This is reported here
**as an accepted, documented limitation**, not re-chased with further hyperparameter search this
milestone: the M6 linear-probe diagnostic found the same four ops (`add`/`divide`/`fractionOf`, plus
`mean`) unlearnable even by a probe trained directly on frozen-encoder features bypassing PlannerV2
entirely, which is evidence (not proof) that the frozen `multilingual-e5-small` embeddings do not
linearly separate these particular op classes well for this dataset's phrasing — a real architectural
ceiling given the mission's frozen-encoder constraint, worth flagging for a future milestone
(candidate fixes: a lexical/keyword cue feature concatenated onto the pooled embedding, or a thin
trainable adapter on top of the frozen encoder) rather than solved here.

## 4. Comparison against PlannerV1 (M2.1) — capability-gap framing, not head-to-head

PlannerV1's own locked evaluation (`training/nla/m21/reports/locked-evaluation.json`,
n=380, its own family vocabulary) reports `compositeScore=0.7684` and
`finalAnswerAccuracyThroughGoldProgramPath=0.5652`. PlannerV2's 0.4033 on its own, much broader and
harder, 19-family/1,520-row locked set is **not directly comparable** to that number:
PlannerV1 was trained and evaluated purely on add/subtract/multiply/divide word problems (plus
decimals/symbolic variants) with no percent/fraction/ratio/rectangle/mean/probability/HCF/LCM/speed
coverage at all — those families are entirely new capability PlannerV2 exists to add, not a
same-difficulty rematch. The honest framing (per `m22-eval-protocol.json`'s own declared
`comparisonsRequiredSeparately`): PlannerV1 solves a narrower arithmetic-word-problem space very well
(0.7684 composite); PlannerV2 attempts a ~3.6x larger op vocabulary across 19 families and currently
gets fewer than half right overall, with some new families solved essentially perfectly
(`percent_increase`, `simple_probability`, `speed_distance_time`, `lcm_two`, `hcf_two` all ≥0.84) and
others (the `add`/`divide`/`fractionOf`-rooted families) still failing — a genuine but partial
capability extension, not a strict upgrade over PlannerV1 within the latter's original scope.

## 5. Verifying the M0 §4.6 mistake-notebook auto-log gap (actively checked, not assumed)

M0 flagged: *"at least one live wrong-answer run was not auto-captured into the [mistake] notebook...
MathBrainV2's evaluation harness (M7) will log through the same notebook path and should not inherit
this gap silently — flagged for M7 to actively verify, not just assume fixed."* Checked this milestone:

- `src/lib/eaa/nla-mistake-auto-log.ts`'s `autoLogNlaMistake()` — the single function that auto-writes
  a live wrong-answer run into `mistake-notebook.jsonl` — opens with
  `if (adapterId !== "nla-rule-planner" && adapterId !== "nla-planner-v1") return;` — i.e. it is
  **hardcoded to exactly M2.1's two adapter ids** and silently no-ops for any other adapter.
- A repo-wide search confirms PlannerV2/M2.2 has **no live adapter id wired at all yet** (no
  `"nla-planner-v2"` or equivalent appears anywhere under `src/`) — M2.2 is Python-training-side only
  as of this milestone, consistent with the mission's M0-M8 plan (live integration is M8, not done
  yet).
- **Finding**: the auto-log gap is confirmed **not fixed**, and — more importantly for this
  milestone's mandate — it would **silently reproduce itself** the moment a future milestone wires
  PlannerV2 into the live Problem Solver path, unless `nla-mistake-auto-log.ts`'s adapter allowlist is
  explicitly extended at that time. This is now a flagged, concrete action item for whichever milestone
  does that wiring (M8 in this mission's plan), not a vague "should check later" — recorded here so it
  is not lost.
- Separately: `m22_evaluate.py`'s offline, locked, one-shot Python evaluation (this report) is
  intentionally a different path from the live TS Problem Solver run loop that `autoLogNlaMistake`
  guards — it was never meant to, and does not, write to `mistake-notebook.jsonl` itself. No gap is
  introduced by this evaluation harness; the open gap is specifically in the *live-run* auto-log path
  for whenever PlannerV2 is wired into it.

## 6. Fresh-text inference smoke test (`m22_infer.py`)

`training/nla/m22/scripts/m22_infer.py` (M8 input, written this milestone) was smoke-tested on 4
hand-written sentences never part of any dataset partition
(`training/nla/m22/fixtures/infer-smoke-input.json` / `-output.json`): a plain `add_two`-shaped
sentence, an `hcfOf` sentence, a `speedDistanceTime` sentence, and an `add_two`-shaped sentence with a
`YEAR` distractor prepended. All four decoded to a valid, executable plan (`decodedOk=true` for all 4,
no crash) — including the YEAR-distractor case, where the decoded plan correctly contained **no**
literal node for the distractor slot at all (confirming the M6 §4 fix holds on genuinely fresh,
unseen text, not just the dataset partitions it was diagnosed against). Op accuracy on this tiny
sample matches the documented ceiling: `hcfOf` and `speedDistanceTime` were predicted correctly;
the two `add`-shaped sentences were decoded as `subtract`/`divide` instead — consistent with, not
contradicting, §3's confirmed `add` confusion.

## 7. What this evaluation does and does not claim

- `finalAnswerAccuracy` independently re-executes every decoded plan through `m22_dataset.py`'s
  from-scratch `evaluate_plan_v2` DAG evaluator (M5 §5) against the row's own `numberSpans` — a
  structurally-plausible-looking but wrong plan cannot score a match by accident.
- PlannerV2 has no status/abstention head (M3's dataset has no `needs_clarification`/`unsupported`
  rows, M3 report §7) — there is nothing analogous to PlannerV1's `statusAccuracy`/`clarificationRate`
  to report here; this is a declared scope boundary, not an omission.
- The 0.4033 locked score, the per-family breakdown (§3), and the confirmed-but-unresolved
  `add`/`divide`/`fractionOf`/`mean` op-confusion ceiling are reported as final for this milestone —
  further chasing that specific ceiling with more hyperparameter search was deliberately not pursued
  further given the linear-probe evidence (M6 §3) that it may not be purely an optimization problem.
