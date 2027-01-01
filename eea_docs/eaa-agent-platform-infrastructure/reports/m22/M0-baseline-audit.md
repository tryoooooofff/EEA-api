# M0 — Repository and Baseline Audit (MathBrainV2 / NLA-M22)

Date: 2026-11-24. Branch: `arena/12eff267-eea`, HEAD `5dc61e6` (clean, in sync with origin).

This is the mandatory first milestone of the "NLA-MathBrainV2 — Autonomous Mathematical
Intelligence Growth Mission". It records the exact starting state of the repository so every later
milestone's claims ("faster than", "more accurate than", "bigger than") are checkable against a
fixed, quoted baseline rather than a remembered one.

## 1. Branch / git state

```
branch:           arena/12eff267-eea
HEAD:             5dc61e6  Problem Solver UI: auto-clear 'Expected answer' field after a run is submitted
HEAD-1:           ba391f6  M2.1: fix real-mistake "give to two recipients" dataset gap, retrain; rename models
HEAD-2:           8857e0c  M2.1: add decimal/symbol literacy to NLA planner dataset, fix cue bugs, retrain
working tree:     clean
origin:           in sync (fetch confirms identical history)
```

No reset, rewrite, or force-push has touched this branch. MathBrainV2 work in this mission adds new
files under `training/nla/m22/` and `reports/m22/`; it does not touch `training/nla/m21/**`,
`src/lib/nla/m21/**`, or any M2.1 checkpoint.

## 2. Baseline test / type-check status (re-verified this session, before any M22 work)

```
npx tsc --noEmit                                                          -> 0 errors
npx tsx --test tests/nla-*.test.ts tests/gen2*.test.ts
                 tests/local-preview-runs.test.ts                          -> 127 tests, 126 pass, 0 fail, 1 skip
npx tsx --test tests/nla-m21-e2e.test.ts (isolated re-run)                 -> 8/8 pass
```

This is the baseline every later milestone must not regress. In particular the 8 M2.1 end-to-end
fixtures (`tests/nla-m21-e2e.test.ts`) are frozen, checkpoint-pinned behavioural evidence for
`planner-v1-selected.pt` (M2.1's PlannerV1) and must keep passing unmodified throughout this
mission — MathBrainV2 is additive, not a replacement.

## 3. Existing NLA model inventory (what is already shipped, for comparison)

| Model | File / entry point | Architecture | Params | Role |
|---|---|---|---|---|
| Rule-based planner (`eea-p1.0-rule`) | `training/nla/m21/scripts/m21_rule_planner.py`, `src/lib/nla/m21/*` via `nla-rule-planner` adapter | hand-written cue-matching + span detection, no learned weights | 0 (deterministic) | Baseline / fallback; locked-eval exact-match **1.0** on `independent.jsonl` (n=380) |
| Neural planner (`eea-p1.0-flash`) | `training/nla/m21/scripts/m21_model.py` (`PlannerV1`), checkpoint `planner-v1-selected.pt` | frozen 384-dim multilingual-e5-small encoder → Linear+GELU+LayerNorm projection (160) → 1-layer bidirectional GRU (96 hidden/direction) → bilinear slot-pointer over ≤5 number spans (1+`MAX_STEPS`=4 roles) → per-step operation head | **368,760** total / trainable (verified by direct instantiation + `parameter_report()` this session, not taken from memory) | Learns which already-detected number span plays which role, in which order, under which operation; locked-eval exact-match **0.7684** on the same `independent.jsonl` |

**Reconciling the "369K vs ~410K" discrepancy noted in the mission hand-off**: the true,
code-measured parameter count of the current (`subtract_then_subtract`-family, seed43) checkpoint
is **368,760**, i.e. "**369K**" is the correct figure (confirmed by instantiating `PlannerV1()` fresh
from `m21_model.py` and summing `p.numel()` over all parameters — this is not a config literal, it
is the actual live module). The "~410K" figure in the mission brief does not match any artifact in
this repository and is treated as an approximate planning figure from the mission author, not a
measurement to reconcile against; MathBrainV2's target band (1.2M–1.5M) is ~3.4×–4.1× this number,
which is the real scaling baseline for M3's architecture design.

Both planners sit **downstream of a frozen, shared sentence encoder** (`multilingual-e5-small`,
INT8 ONNX, 384-dim) that neither planner trains and that MathBrainV2 will also not retrain — see
§5.

## 4. Known limitations carried in from M2.1 (what MathBrainV2 must not repeat)

Pulled from `training/nla/m21/reports/m21-final-report.md` (Sections 5, 7, 8, 9) and the
mistake-notebook (`training/nla/m21/experiments/mistake-notebook.jsonl`, 22 entries as of this
session):

1. **Single-family generalization gaps.** Adding one new template family to fix one reported bug
   (the "give away twice" subtract-then-subtract family) fixed the *exact* reported sentence but
   left a same-family, different-wording sentence ("chicken" vs "apple" surface form) still wrong,
   and *regressed* the overall locked composite score (0.7897 → 0.7684). This is the clearest
   evidence in the repository that per-incident dataset patching does not generalize reliably at
   this model scale / training-set size — directly motivating MathBrainV2's much larger (≥10,000
   row), family-balanced dataset and its typed AST/DAG execution layer (reusable, compositional
   structure instead of one flat per-family template).
2. **No percentage-of-a-whole / compound-interest support.** Mistake-notebook entries show
   repeated failures on "5% interest", "15% price increase", "5% of 100/200 students late" — the
   model treats a percentage as a plain number rather than as an operator over a base. Confirmed
   unresolved in both rule and neural planners as of this session (see mistakes logged for
   `100*1.05`-shaped problems: predicted 99.95 / 95 / 195 vs. correct 105 / 5 / 10).
3. **Raw arithmetic expressions, not just word problems, appear in real usage.** Two
   mistake-notebook entries (`1000*20/25=`, `100*10*25.5/20`) are bare expressions a user typed
   directly, with no word-problem wrapper at all. M2.1's planner, built purely for word-problem
   number-span pointing, has no path for this. MathBrainV2's tokenizer/AST layer (M1–M2) must treat
   a bare expression as a (degenerate, single-step) case of the same typed grammar, not an
   out-of-scope input.
4. **Decode-time duplicate-slot collisions ("unresolved").** `decode_plan()`'s exclusive
   slot-assignment fix (M2.1, commit `2f55b43`) reduced but did not eliminate "slot used more than
   once" rejections on harder multi-step chains (e.g. the 120-RMB three-expense ZH example above).
   MathBrainV2's typed AST with *reusable slots* (the mission's explicit design requirement) is the
   direct architectural answer: a slot should be bindable by reference, not have to be re-pointed-at
   independently per step.
5. **Rule planner's cue-list approach is brittle to phrasing it wasn't given a cue for** — it
   reports `needs_clarification` (`rule_engine_no_operation_cue_matched`) on several of the
   percentage and distractor-heavy problems above, i.e. it is precise (1.0 on the family-matched
   independent set) but not broad-coverage; it is also the first production instance in this
   repository of the mission's "spurious-abstain" failure mode, confirmed open rather than fixed.
6. **Mistake-notebook auto-log gap**: at least one live wrong-answer run (the original "110 vs 50"
   report) was not auto-captured into the notebook; root cause still not found. MathBrainV2's
   evaluation harness (M7) will log through the same notebook path and should not inherit this gap
   silently — flagged for M7 to actively verify, not just assume fixed.
7. Known still-open bugs out of MathBrainV2's scope for this mission (carried forward, not to be
   silently fixed or silently ignored — they stay out of scope because they live in M2.1's rule
   engine, not in the new model): ZH/EN principal+interest compounding in the *rule* planner; ZH
   "一本书" spurious NUM-span match on bare "一".

## 5. Encoder asset availability

`src/lib/nla/model-manifest.json` (the **browser-side** runtime manifest) is still the gate-0
placeholder (`status: "awaiting_gate1a_model_weights"`, `assets: []`) — the client-side loader path
was never wired to a real asset and is irrelevant to Python-side training, which never goes through
it.

For **training**, the actual asset is already present and verified in this sandbox, recovered by
`training/nla/m14_m2/scripts/recover_environment.sh` earlier in the project's history and still
live under `/tmp`:

```
/tmp/eaa-nla-cache/assets/orig/model.onnx                                          (raw FP32 encoder)
/tmp/eaa-nla-cache/assets-pinned/nla-model-assets-d7841a5ad9a08a36e3434bb7706df99425834a58/
    encoder-v1/model_int8.onnx                                                     (pinned-commit copy)
/tmp/eaa-nla-cache/gate1a-bundle/pruned/pruned/model-int8.onnx                     (pruned+INT8, what
                                                                                     m13_features.py /
                                                                                     m21 actually load)
```
`recover_environment.sh` pins expected prefixes `onnx=4d24e2bc…`, `tokenizer=0b44a9d7…` (from
`training/nla/m13/audit/artifact-inventory.json`) and fetches via
`codeload.github.com/tryoooooofff/nla-model-assets/tar.gz/...`, which is inside this sandbox's host
allowlist — so the asset is both present now and independently re-fetchable if a reset ever clears
`/tmp` again. `/tmp` is explicitly NOT snapshotted across turns per this environment's rules, so a
later session must re-run `recover_environment.sh` (or the equivalent `m13`/`m21` bootstrap) before
training if `/tmp` has been cleared — this is expected, not an error.

**Decision for this mission**: MathBrainV2 reuses the identical frozen-encoder contract M2.1 uses
(same 384-dim multilingual-e5-small INT8 ONNX, same "encoder is only ever read, never
back-propagated through" discipline) and reuses the **same recovery/feature-extraction pipeline**
(`m13_features.py`'s cache-identity + ONNX session pattern) rather than inventing a second one.
MathBrainV2's own feature cache lives under `training/nla/m22/cache-manifests/` and
`/tmp/eaa-nla-cache/m22/features`, keyed the same way (encoder+tokenizer+data+config hash) so a
stale cache is always detected rather than silently reused.

## 6. Scope boundary for this mission (restated from the mission brief, for the record)

Hard constraints acknowledged and will be respected throughout M1–M8:
- No reset of this branch; no deletion of M2.1 checkpoints (`planner-v1-selected.pt` and siblings
  under `training/nla/m21/checkpoints/`); no replacement of the frozen encoder; no rewrite of M2.1
  architecture (`m21_model.py`, `src/lib/nla/m21/**`); no modification of unrelated Gen1/Gen2
  functionality; no removal of existing tests to make failures disappear.
- MathBrainV2 is new and additive: `training/nla/m22/**`, `reports/m22/**`, and (once a UI
  integration point is reached) a new, separate adapter id — never an edit of the existing
  `nla-planner-v1` / `nla-rule-planner` adapters' behaviour.
- Dataset/eval integrity: split by template family (not naive random split) to prevent leakage; the
  M22 locked test set is built before final checkpoint selection and is not read during development,
  exactly as M2.1 already does for `independent.jsonl` (see Section 4 of
  `m21-final-report.md`, "the one time `independent.jsonl` was read for scoring").

## 7. Immediate next milestone

M1 — Cambridge IGCSE 0607-aligned math notation inventory and math-aware tokenizer design, to be
delivered as `training/nla/m22/math-symbol-inventory.json` and
`training/nla/m22/syllabus-coverage.md`, plus a first tokenizer implementation under
`training/nla/m22/scripts/`.
