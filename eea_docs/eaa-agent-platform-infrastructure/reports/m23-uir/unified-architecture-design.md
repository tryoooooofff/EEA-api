# Unified Architecture Design — NLA "M11 Unified Intelligence Research"

> **PATH REDIRECTION NOTICE (restated per session policy).** The directive's requested paths
> `training/nla/m11/` and `reports/m11/` are occupied by an unrelated, already-completed milestone
> ("NLA M1.1", experiment `eea-nla-m11-20261124-01`). All work for this program lives instead under
> `training/nla/m23-uir/` and `reports/m23-uir/`, with every requested deliverable filename mapped
> 1:1 (this file is the requested `unified-architecture-design.md`). See
> `reports/m23-uir/00-stage0-stage1-audit.md` for the full redirection rationale and Stage 0/1 audit.

**Status: Completed** (Stage 2 deliverable). Supersedes nothing; the three architectures described
here were implemented, trained, and compared in Stage 3 — see `300k-pilot-experiments.md` for results
and `300k-failure-analysis.md` for the two confirmed bugs found and fixed while producing them.

## 1. Problem recap (from Stage 1 audit)

PlannerV1 (`m21`) and PlannerV2 (`m22`) cannot represent more than one final answer per request, at
three independent code layers (contracts' single-`answer` `finish` action, PlannerV2's
`MAX_COMPUTE_NODES=2` hard cap, PlannerV1's single flat `MathPlan` accumulator). This program's goal
is a new architecture — not an incremental patch — built around a persistent, typed, multi-output
working-memory state shared between a Language responsibility and an Execution responsibility.

## 2. Shared foundation (common to all three candidates)

All three candidates consume the SAME typed state, action grammar, tool registry, dataset, and
tokenizer, so a architecture comparison is a comparison of information-flow topology only, never of
data or label format differences. See `training/nla/m23-uir/scripts/`:

- **`m23_state.py`** — bounded discrete action grammar. The model never free-generates a number; it
  only classifies WHICH tool/operand/goal/mode to use next. Vocab sizes: `MAX_KNOWN_VALUES=8`,
  `MAX_TOOL_RESULTS=6`, `MAX_REFS=14` (+1 `REF_NONE` sentinel = 15-way ref classification),
  `MAX_OUTPUTS=4` (+1 `GOAL_NONE` sentinel = 5-way goal classification), `MAX_STEPS=20`. 6 modes
  (`understand, plan, tool, observe, verify, respond`), 8 actions (`parse, select_goal, call_tool,
  note_observation, bind_output, mark_unresolved, replan, done`), 10 tools (`none` + 9 deterministic
  arithmetic/statistics ops). `EpisodeState` is the `conversation_state` object from the directive's
  Part II item 3, populated for real (not just illustrated) in every training row.
- **`m23_tools.py`** — the closed, deterministic tool registry (`add, subtract, multiply, divide,
  mean, median, range, gcd, lcm`). This is the ONLY place a number is ever computed, for the dataset
  generator, the trainer's teacher-forced environment, and the evaluator's free-running simulator
  alike — mirroring `src/lib/eaa/calculator.ts`'s role as the single source of numeric truth in
  production. **The model never predicts a numeric value directly.**
- **`m23_dataset.py`** — synthetic multi-output / multi-step trajectory generator, 12 families, 3
  disjoint wordings per family (train/validation/test), disjoint name pools per split. See
  `300k-pilot-experiments.md` Sec 2 for the full family list and generation report.
- **`m23_tokenizer.py`** — compact word-level (Latin) / char-level (CJK) tokenizer, digits normalized
  to a single `<NUM>` token (actual values never flow through subword tokens — only through
  `known_values`/the ref table). Fit on all three splits' raw TEXT (never labels) — a documented,
  flagged pilot-scale deviation from strict train-only fitting (see that file's docstring), made to
  keep this pilot's judging criterion (structural mechanics) decoupled from incidental word-OOV noise;
  the Pro stage must use a real subword/BPE tokenizer or a demonstrably-sufficient train-only vocab.
  Final vocab size (fit on the shipped dataset): **234 tokens**.
- **`m23_state.build_step_features`** — the "State Encoder" the directive's Part XI item 19 asks for:
  a small, fixed `FEATURE_DIM=79`-wide, purely STRUCTURAL vector (one-hot known-value count, one-hot
  tool-result count, a last-call-failed bit, per-output one-hot status/type for all `MAX_OUTPUTS`
  slots, one-hot mode) — never a raw numeric magnitude. Built identically by the dataset generator
  (from ground truth, for teacher forcing) and the evaluator's free-running simulator (from the
  model's own trajectory so far), so train/eval feature construction can never silently diverge.

## 3. Embedding-budget approach

Per Part XVIII item 18, the compact-vocabulary route was adopted: `V=234` (well under the `V<=2500`
ceiling), `d_model=48` for all three architectures. Embedding parameter count is consequently tiny
(≤11.3K of the ~293K budget, 3.7–3.9%) — see the per-architecture breakdowns in Sec 5. No weight tying
was needed (no decoder vocabulary to tie against — this is a classification-only pilot). The frozen
reference encoder route was not used; there is no existing frozen encoder for this task.

## 4. The three candidate architectures

All three share one discipline: at every step, a recurrent cell consumes `[relevant context,
step_features]` and a small set of linear classification heads read off its hidden state. They differ
ONLY in (a) whether there is one encoder/trunk or two, and (b) whether the two "modules'"
responsibilities get separate head weights or one shared head-set.

### Architecture A — Independent Models (control baseline)

```
text ---> [TextEncoder: Embed+GRU] ---> text_context --(parsed_types, LanguageHead)--> output-count/types
                                             |
                                             v  (ONE-TIME handoff, DETACHED --
                                                 see 300k-failure-analysis.md Sec 1)
                                        exec_hidden0 = tanh(Linear(text_context))
                                             |
                               (step_features_t) -> [GRUCell] -> exec_hidden_t --(ExecutionHead)--> action/tool/operand/goal/done
                                             ^_____________________|  (loops over steps; NEVER sees text again)
```

This is the literal realization of "two isolated models connected only by a one-shot JSON handoff."
`text_context` is computed once; `handoff` projects it into the execution GRUCell's initial hidden
state; after that, the execution recurrence runs on `step_features` ALONE for the rest of the episode,
with **no further access to the text or the language module's hidden state.** The handoff is
`.detach()`-ed on the language side (Sec 1 of the failure analysis explains why this control needed to
be enforced explicitly, not merely intended) — the real-world analog of a JSON object crossing a
process boundary, through which gradient cannot flow back.

### Architecture B — Shared Backbone, Dual Specialists (primary candidate)

```
text ---> [TextEncoder: Embed+GRU] ---> text_context  (held fixed per episode, read at EVERY step)
                                             |
            step_features_t ---------------[+]---> [Memory Controller: GRUCell] ---> memory_t
                                                              |              |
                                                     LanguageHead(memory_t)  ExecutionHead(memory_t)
                                                     (parsed_types)          (action/tool/operand/goal/done)
```

ONE shared text encoder and ONE shared recurrent Memory Controller are available to BOTH
responsibilities at EVERY step (not just at a one-shot handoff). Two specialist head-sets read the
SAME shared hidden state with their own learned weights — parameters are shared in the trunk,
specialized only in the heads. This is the architecture Part I's "two cooperating specialists sharing
persistent typed working memory" most directly maps onto, and is this program's primary candidate.

### Architecture C — Unified Recurrent Model (mode-conditioned, fully undifferentiated)

```
text ---> [TextEncoder: Embed+GRU] ---> text_context
                                             |
  step_features_t, mode_embedding(mode_t) -[+]-> [Memory Controller: GRUCell] -> memory_t -> UnifiedHead(memory_t)
                                                                                              (ALL outputs, one head-set)
```

Identical trunk to B, but there is only ONE head-set total, shared across every responsibility
(language AND execution). A learned mode embedding (`understand/plan/tool/observe/verify/respond`,
`mode_dim=12`) is concatenated into the Memory Controller's input so the single head-set can tell what
kind of decision is currently being asked of it. This tests whether mode-conditioning alone, with zero
architectural specialization, is sufficient — i.e. whether B's dual specialist heads are earning their
extra parameters, or whether a single undifferentiated head-set does just as well once it can see
which mode it's in.

## 5. Parameter budgets (verified, `python3 m23_model.py`)

All three are tuned to land in the same ~292–296K window (within 1.4% of each other) so comparisons
are not confounded by capacity differences. Every breakdown is **disjoint categories summing exactly
to the reported total** (enforced by an `assert` in `m23_model.py`'s `__main__`).

| Architecture | Total params | Embedding | Shared backbone | Memory controller | Language specialist | Execution specialist | Other |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (Independent) | 293,403 | 11,232 | 0 | 154,470 | 87,080 | 13,831 | handoff 26,790 |
| B (Shared+Dual) | 291,953 | 11,232 | 90,000 | 171,450 | 7,680 | 11,591 | — |
| C (Unified) | 295,961 | 11,304 | 90,000 | 176,850 | 0 | 0 | unified_head 17,807 |

"Total incl. embeddings" = the Total column above (embeddings are included, not added on top — there
is no separate frozen-embedding-plus-adapter path in this pilot). "Trainable Non-Embedding Backbone" =
Total minus Embedding: A = 282,171; B = 280,721; C = 284,657. No existing encoder was frozen or reused
as a teacher for this pilot; all three are trained fully from random initialization.

Checkpoints are self-describing: `torch.save` includes `total_params`, `param_breakdown`, the full
per-epoch `history`, and the tokenizer vocabulary, so any checkpoint can be independently re-verified
without re-running the trainer (see `training/nla/m23-uir/checkpoints/pilot-{A,B,C}-seed{17,29,43}.pt`).

## 6. Control loop realized by each architecture

Per Part I: Understand → Plan → Act → Observe → Update State → Replan → Verify → Respond. In this
pilot's bounded realization (`m23_state.MODES`), that collapses to 6 steps the harness drives in a
scripted OUTER order (see `m23_evaluator.py`'s module docstring for the exact control loop and its
documented divergences from a fully open agent): `understand` once; then for each of the model's own
predicted pending outputs, `plan → [tool → observe → verify]* → (next output)`; finally `respond`.
Every DECISION inside that scripted order (how many outputs, which goal, which tool, which operands,
whether a result resolves the goal, whether to retry after failure, whether the episode is done) comes
from the model, never from gold data, in the evaluator's free-running mode (teacher forcing is used
only during training — see `m23_trainer.py`).

## 7. Data schema (used identically across generator/trainer/evaluator)

One training row (`training/nla/m23-uir/data/{train,validation,test}.jsonl`):

```json
{
  "text": "...", "language": "en|zh|mixed", "family": "...", "id": "...",
  "known_values": [{"value": 13.0, "surface": "13"}, ...],
  "requested_outputs": [{"id": "out_0", "type": "mean"}, ...],
  "state": { "...full conversation_state object (Part II item 3 shape), including final
              requested_outputs with resolved/unresolved status and value..." },
  "steps": [ {"mode": "...", "action": "...", "tool": "...", "operand_a": int, "operand_b": int,
               "goal": "0"|null, "done": bool, "parsed_output_types": [...]|null }, ... ],
  "step_features": [ [79 floats], ... ]   // one per step, aligned 1:1 with "steps"
}
```

## 8. Limitations flagged at design time (carried into the failure analysis / Pro design)

1. Variadic tools (`mean/median/range`) are only ever called over EVERY currently-known value in this
   pilot's dataset (never a subset) — `operand_a`/`operand_b` carry no information for those steps;
   `m23_state.resolve_tool_operands`'s docstring documents this and flags it as a Pro-stage gap (a
   richer operand encoding, e.g. a bitmask head, would be needed for subset selection).
2. `MAX_OUTPUTS=4` / `MAX_STEPS=20` are real, documented caps, not "unbounded" claims.
3. The tokenizer's all-split vocabulary fit (Sec 2 above) is a pilot-scale deviation that must not be
   inherited by the Pro stage.
