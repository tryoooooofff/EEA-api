# M5 — PlannerV2 Data Pipeline Report (MathBrainV2)

Status: **COMPLETE**. `training/nla/m22/scripts/m22_data.py` turns the M3 dataset's JSONL rows into
the exact tensors `PlannerV2.forward()` (M4) consumes, builds supervision targets from each row's gold
`MathPlanV2`, and independently re-executes decoded plans for scoring. It mirrors
`training/nla/m21/scripts/m21_data.py`'s overall shape (same frozen-encoder-features-on-disk design,
same train/collate/predict/evaluate split) but everything downstream of the encoder is new, built for
PlannerV2's fixed two-compute-node targets instead of PlannerV1's flat step list.

## 1. Frozen encoder features: extracted once, cached, never recomputed under training

MathBrainV2 reuses the exact INT8 ONNX `multilingual-e5-small` encoder M2.1 uses — it is never
fine-tuned. Its 384-dim token embeddings for every row in `train`/`validation`/`independent` are
extracted once into `.npz` files under `/tmp/eaa-nla-cache/m22/features/` (one `h{i}`/`o{i}` pair per
row: per-token hidden states and their character offsets). The cache is keyed by a hash of
(encoder weights sha256, tokenizer sha256, each partition's data sha256, extraction settings) —
recorded in `training/nla/m22/cache-manifests/features-<cacheKey>.json`, with
`features-latest.json` pointing at the active key (`0ec37bbd8ffea25da8ea843180c7459a` for the final
run: 11,970 train / 1,520 validation / 1,520 independent rows, max 38 tokens, no truncation on any
partition, CPU ONNX Runtime, batch size 32). `m22_train.py`/`m22_evaluate.py` load this cache rather
than re-running the encoder, so training iterates over fixed, already-computed features — the only
trainable parameters ever touched are PlannerV2's own (M4 §4).

## 2. Number-span pooling: turning token embeddings into per-slot vectors

Each row's `numberSpans` (both `NUM` and `YEAR`-distractor kinds, M3 §5) are mapped from character
offsets onto token indices via `trim_offsets`/`token_range` (strips surrounding punctuation/whitespace
first, same helper as M2.1's `m21_data.py`, then takes every token whose offset range falls inside the
span). `collate()` turns this into a `[batch, MAX_NUMBERS, seqLen]` mean-pooling matrix (`slotPool`,
uniform weight `1/span_width` over the matched tokens) plus a `[batch, MAX_NUMBERS]` `slotMask` marking
which of the 5 candidate slots exist for this row — this is PlannerV2's only access to "which numbers
exist in the text and where", exactly mirroring how PlannerV1 forms its own slot candidates.

## 3. Target construction: `MathPlanV2` → `PlanTargets`

`targets_from_plan()` walks a row's gold plan graph and produces one `PlanTargets` record:
`num_compute` (0 or 1, i.e. 1 vs 2 compute nodes), `output_type`, and per-node `{op, direction,
solve_for, operands}` tuples. Operand targets are built by resolving each operand field (e.g.
`add`'s `left`/`right`, `fractionOf`'s `base`/`numerator`/`denominator`) to either a literal's
`numberSlot` index or — for node2 only — a sentinel index (`max_numbers`) meaning "node1's own output",
which is exactly the reusable-slot mechanism M4 §2 describes. Two invariants from the M4 architecture
audit are enforced defensively here too: `compute_names[-1] != result_node` and
`len(compute_names) > MAX_COMPUTE_NODES` both raise `ValueError` and the row is **dropped** (counted
and logged, not silently miscoded) — in practice this fires 0 times over all three partitions, since
the M3 dataset audit (M4 §2) already confirmed 0 rows violate either invariant across 15,010 rows.

## 4. Loss: per-head cross-entropy with an explicit NaN-poisoning guard

`compute_loss()` sums ten independent `cross_entropy(..., ignore_index=-100)` terms (one per head,
plus 3 operand roles × 2 nodes). A real bug was found and fixed in this milestone's early iterations:
PyTorch's `cross_entropy` with `reduction='mean'` returns **NaN**, not `0`, when every example in a
batch has an ignored (`-100`) target for that head — which happens routinely here since
`direction`/`solveFor` only apply to 2 of 14 ops, so a batch can easily have zero `percentChange` or
`speedDistanceTime` rows. A NaN in one small-support head's loss silently poisons the *summed* total
loss and therefore every parameter's gradient, not just that head's. `_safe_ce()` guards this: when a
head's batch has no valid targets at all, it returns a proper zero with no gradient contribution
(`logits.sum() * 0.0`) instead of calling `cross_entropy` and risking a NaN. This is a correctness fix
to the training signal itself, documented here because without it `node1Direction`/`node1SolveFor`/
`node2Direction`/`node2SolveFor`'s near-certain empty batches would have periodically zeroed out
*all* gradients, not just degraded accuracy on 2 of 14 ops — the kind of bug that looks like "training
instability" rather than a loss-function defect.

## 5. Decoded-plan execution and evaluation

`execute_decoded_plan()` re-executes a **decoded** plan (`m22_model.decode_plan()`'s output, M4 §2)
through `m22_dataset.evaluate_plan_v2` — the same from-scratch Python DAG evaluator the M3 dataset was
triple-verified with (M3 report §4) — against the row's own `numberSpans`, never against the
dataset's precomputed `goldAnswer` directly. This means a model that predicts a plan shape that merely
*resembles* the gold plan but points at a wrong operand cannot score a match by accident: the decoded
plan is actually run. `evaluate()` aggregates this into `finalAnswerAccuracy`,
`decodeFailedRate` (decode producing no valid plan at all, e.g. insufficient distinct operand
candidates for the predicted op), and per-family/per-language breakdowns — the exact shape
`m22_evaluate.py` (M6/M7) reports on the locked partition.

**A second, more serious bug was found in this execution path during M6** (not M5): `decode_plan()`
itself (M4, not this file) was constructing a spurious unused literal node for every available number
span — including `YEAR` distractors — which `evaluate_plan_v2` always rejects when present, even if
unreferenced. This made every row containing a YEAR distractor fail execution regardless of whether
the model's predictions were otherwise correct. See `reports/m22/M4-architecture-report.md` §6 and
`reports/m22/M6-training-report.md` §4 for the full diagnosis and fix — it lived in `m22_model.py`'s
decode step, not in this file's execution/evaluation code, but is recorded here too since it was only
found by instrumenting this module's `evaluate()`/`execute_decoded_plan()` output per-bucket.

## 6. What `m22_data.py` deliberately does NOT do

- It never reads `independent.jsonl` itself with intent to train on it — `load_partition()` is generic
  over partition name, and the discipline of "only `m22_evaluate.py` reads the locked partition" is
  enforced by which *script* calls it (M6-eval-protocol.json), not by this module refusing the name.
- It has no retry/fallback number-span auto-detection: if a row's `numberSpans` don't align to any
  token, the nearest token is used (never silently dropped), but spans are always expected to already
  exist on the row — fresh-text inference without pre-supplied spans is `m22_infer.py`'s job (M8), not
  this module's.
