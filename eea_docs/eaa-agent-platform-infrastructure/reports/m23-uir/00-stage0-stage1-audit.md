# NLA "M11 — Unified Intelligence Research" — Stage 0 & Stage 1 Audit

**Naming note (read this first).** The request that started this work titles itself "NLA M11" and
asks for deliverables under `reports/m11/...` and `training/nla/m11/...`. **Those paths are already
occupied** by a *different, already-completed and historically-preserved* milestone:
`training/nla/m11/` / its reports are **"NLA M1.1 — Compositional Relation Reconstruction, Clause-Level
Intent and Controlled Retraining"** (see `training/nla/m11/reports/m11-final-report.md`,
experiment `eea-nla-m11-20261124-01`), unrelated to this Unified Intelligence Research program. Per
this program's own Part XVI ("Preserve all existing historical results... Do not use historical locked
examples for training...") and Part XVI's general historical-preservation intent, **nothing in this
program may write into `training/nla/m11/` or `reports/m11/`.**

All deliverables for this program instead live under:
- `training/nla/m23-uir/` (code, data, checkpoints) — continuing the `m21`/`m22` numbering lineage
  (M2.1 flat-chain planner, M2.2 DAG planner), since this program is the next step in that same
  mathematical-reasoning lineage, now generalized to language+execution co-design.
- `reports/m23-uir/` (all markdown/JSON reports), with filenames otherwise matching the program's
  requested names one-for-one (e.g. `reports/m23-uir/unified-architecture-design.md` instead of
  `reports/m11/unified-architecture-design.md`).

This substitution is noted at the top of every report in this set.

---

## Stage 0 — Repository and Environment Recovery

| Item | Value |
| --- | --- |
| Branch | `arena/8af9364e-eea` (PR #8, open) |
| HEAD at start of this program | `30e9bed101a413d0693ceef4956727bc70490774` |
| `git status` | clean |
| Node | v22.22.3 |
| Python (`training/.venv`) | 3.11.2 |
| CPUs | 2 |
| RAM | 3.8 GiB total, ~2.6 GiB available |
| GPU | **none** — all training in this program is CPU-only |

**Existing NLA checkpoints found (preserved, not touched):**

| Model | Checkpoints | Trained params (actual, loaded from the selected checkpoint's own config) |
| --- | --- | --- |
| PlannerV1 (`nla-planner-v1`, M2.1) | `training/nla/m21/checkpoints/planner-v1-{seed17,seed29,seed43,selected}.pt` | **368,760** |
| PlannerV2 (`nla-planner-v2`, M2.2) | `training/nla/m22/checkpoints/planner-v2-{seed17,seed29,seed43,selected}.pt` | **1,316,816** |

**Finding (minor, pre-existing, out of scope to fix here):** `src/lib/eaa/contracts.ts` labels
`nla-planner-v2` as `"parameters": "369K"` in the model registry shown to users. The actual selected
checkpoint (`hidden_in=384, projection=224, gru_hidden=160, op_classes=14`) has **1,316,816**
parameters — ~3.6x the displayed figure. This is a documentation defect, not a cause of the accuracy
problem audited below; flagged here for the record, not fixed in this program (out of this program's
stated scope).

Both frozen encoder artifacts (`model-int8.onnx`, `tokenizer.json`) used by both planners are present
under `/tmp/eaa-nla-cache/gate1a-bundle/pruned/pruned/` and were **not** modified or re-counted as
part of any new model's trainable budget anywhere in this program (see Part XVIII accounting in
`unified-architecture-design.md`).

---

## Stage 1 — Real Failure Audit

### 1.1 The reported baseline

The request states an informal real-usage baseline of **~1.5/10 correct answers for both P1
(`nla-planner-v1`) and P2 (`nla-planner-v2`), no meaningful difference between them**, discovered
through hands-on testing of the Visitor Problem Solver UI built earlier in this session. This number
does **not** appear anywhere in the repository's existing locked-benchmark reports — it is new,
first-hand evidence, not a previously documented metric. It is recorded here as the motivating
baseline for this program and **not treated as tunable** (no training data in this program is drawn
from, or fit to, that specific anecdotal evaluation).

For contrast, the two models' **locked, narrow-distribution benchmark** numbers are
(`src/lib/eaa/contracts.ts`, `reports/m22/M7-evaluation-report.md`, `training/nla/m21/reports/m21-final-report.md`):

| Model | Locked-benchmark headline metric | Informal real-usage (this program's premise) |
| --- | --- | --- |
| PlannerV1 | 0.79 composite | ~0.15 |
| PlannerV2 | 0.40 finalAnswerAccuracy | ~0.15 |

**This gap is itself a primary finding.** Both models were trained and evaluated exclusively on
sentences drawn from a small, closed set of **template families** with controlled phrasing,
controlled name pools, and controlled number-span placement (`m21_dataset.py` / `m22_dataset.py`).
A real user's free-form phrasing — different word order, colloquial constructions, unseen
combinations of known concepts, requests the templates never express at all (see 1.3) — falls almost
entirely outside that narrow distribution. A 0.79/0.40 locked score was never evidence of open-ended
natural-language robustness; it was evidence of narrow-template mastery. This program's Part IV
(language dataset diversity) and Part XIV (a frozen *real-use* benchmark, never tuned against) exist
specifically to stop reporting narrow-template numbers as if they were real-world capability.

### 1.2 Root cause of the single-answer limitation (confirmed in code, three independent layers)

The user's second observation — **the system returns only one answer even when multiple independent
answers are requested** — is not a training deficiency. It is enforced structurally, at three
separate layers, each of which would have to change even with perfect training data:

**Layer 1 — the orchestration contract itself admits only one answer per run.**
`src/lib/eaa/contracts.ts`:
```
export type AgentAction =
  | { type: "finish"; answer: string; summary: string; verified: boolean; ... }
  | ...
export interface ModelAdapter { ...; infer(input: InferenceInput): Promise<AgentAction> }
```
Every adapter in the whole EAA platform (not just the NLA ones) communicates its result as **one
`answer: string`** per run. `runtime.ts` and `local-preview-runs.ts` both stop their step loop the
instant any adapter returns `type: "finish"`, and persist exactly that one string as `run.result`.
There is no representation anywhere in the harness for "this run resolved N independent requested
outputs" — even an adapter that *internally* computed three numbers would have nowhere to put more
than one of them.

**Layer 2 — M2.2 (PlannerV2)'s decoder is hard-capped at exactly 2 compute nodes, one declared result.**
`training/nla/m22/scripts/m22_model.py`:
```python
MAX_COMPUTE_NODES = 2
...
self.num_compute_head = nn.Linear(pooled_dim, MAX_COMPUTE_NODES)  # predicts 1 or 2 nodes
```
and (module docstring, verbatim): *"The result node is always whichever compute node is LAST (node1
if numCompute==1, else node2)"*. `src/lib/nla/m22/types.ts`'s `MathPlanV2.resultNode: string` is a
single field, by construction. Even a perfectly-trained PlannerV2 is **architecturally incapable**
of expressing "compute the mean, AND the median, AND the range" — not because it has not learned to,
but because its own output head has nowhere to write a second or third final answer. The DAG's
"reusable slot" feature (one intermediate value feeding two downstream nodes) is a different
capability than "the plan declares two independent final answers," and the codebase's own module
docstring is explicit that only the former was ever built.

**Layer 3 — M2.1 (PlannerV1)'s plan is a single flat accumulator chain, by definition.**
`src/lib/nla/m21/types.ts`:
```typescript
export interface MathPlan {
  status: PlanStatus;
  initialSlot?: number;
  steps: PlanStep[];   // each step folds into ONE running accumulator
  expectedOutputType?: PlanOutputType;
}
```
There is exactly one accumulator, seeded once (`initialSlot`) and updated by each `PlanStep` in
strict sequence. There is no mechanism for "start a second, independent accumulator for a second
requested quantity." `training/nla/m21/scripts/m21_dataset.py`'s dataset generator itself only ever
produces one `goldAnswer` per example — the training data never once contained a multi-output
example for this model to learn from, independent of what the architecture could represent.

**Conclusion.** All three layers would need to change for multiple independent requested outputs to
ever reach a user, which is exactly this program's Part I premise ("do not build two completely
isolated models connected only through one JSON handoff") and exactly why Part III, item 3's shared
state schema is built around `requested_outputs: [...]` (an open list) rather than a single
`finalAnswer` field, and why Part VIII's benchmarks explicitly score output *completeness*, not just
correctness of whichever single answer came back.

### 1.3 Secondary contributing factors to the ~1.5/10 real-usage score

Independent of the single-output defect, code inspection surfaces concrete contributors to poor
accuracy on *any single* requested answer, consistent with the 0.79→~0.15 and 0.40→~0.15 collapse
from locked-benchmark to real usage:

1. **Closed, narrow template vocabulary.** `m21_dataset.py` / `m22_dataset.py` each define a fixed
   small set of sentence templates per family with a bounded name pool and a bounded operation
   vocabulary (14–19 op families for V2, 4 for V1). A user's own colloquial phrasing, unseen entity
   names, or unfamiliar sentence structure is out-of-distribution for the encoder's fine-tuned
   classification heads, which were never exposed to that diversity.
2. **Hand-scoped auto span-detection is explicitly a live-demo-only regex heuristic**, documented in
   its own module docstring as "never trained, never evaluated... WILL misfire on some inputs" — any
   wrong or missed number span silently derails every downstream step (the planner can only select
   among spans it is handed; a bad span makes the whole plan point at the wrong quantity, with no
   recovery path). The measured benchmark's 0.79/0.40 numbers never exercise this heuristic at all
   (every benchmark and e2e-test row supplies hand-authored spans) — it is a fully untested, fully
   unscoped-for component standing directly in front of every real user interaction.
3. **No replanning loop at all for PlannerV2**, and a narrow bounded-repair loop for PlannerV1 — so a
   single wrong early decision (wrong operation, wrong operand slot) is rarely recoverable once made,
   regardless of how good later steps are.
4. **No tool/environment grounding loop** in the sense Part V describes: both planners emit a
   complete plan in one forward pass and then execute it open-loop; neither model ever *observes* an
   intermediate tool result and *conditions further decisions* on it before committing to the rest of
   the plan. This directly matches Part I's criticism ("the model must observe actual results,
   replan") and Part V/IX's call for an iterative interpret→plan→act→observe→replan loop instead of a
   single forward pass.
5. **No shared continuous state across the two planning stages.** Both pipelines pass exactly one
   JSON object (`MathPlanCandidate`/`MathPlanCandidateV2`) from Python inference to the TypeScript
   Verifier/Executor, and nothing passes back — this is precisely "two completely isolated models
   connected only through one JSON handoff," named in Part I as the pattern NOT to build going
   forward.

### 1.4 What this audit changes about the development plan

Items 1.2 and 1.3 jointly justify Part I's "do not continue optimizing small benchmark scores"
instruction: incremental retraining of either existing planner, on the existing architecture, cannot
fix the single-output defect (an architectural ceiling, not a data problem) and would only
marginally move the real-usage number even if per-answer accuracy improved, because every multi-output
request would still return exactly one value. The rest of this program (Stage 2 onward) treats the
single-output ceiling, the closed-template distribution, and the missing observe/replan loop as the
three concrete, falsifiable problems the new architecture must demonstrably solve — not as
restated goals, but as the specific pass/fail criteria the 300K pilot experiments in Stage 3 are
designed against.

**Status: Stage 0 — Completed. Stage 1 — Completed.**
