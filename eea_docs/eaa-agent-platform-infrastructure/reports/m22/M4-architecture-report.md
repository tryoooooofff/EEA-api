# M4 — PlannerV2 Neural Architecture Report (MathBrainV2)

Status: **COMPLETE**. `training/nla/m22/scripts/m22_model.py` defines PlannerV2, a 1,316,816-parameter
neural model over the frozen E5-small encoder that decodes a `MathPlanV2` named-node DAG.

## 1. Design goal and constraint

MathBrainV2's job is to map natural-language text to a `MathPlanV2` (`src/lib/nla/m22/types.ts`): a
small DAG of named nodes, each either a `literal` (grounded in a number span) or one of 14 compute
ops, where any node can be referenced by name from more than one downstream node (the "reusable slot"
the mission requires, which M2.1's flat per-step plan cannot express). The target parameter band from
the mission brief is 1.2M-1.5M (compare PlannerV1's measured 368,760 — see
`reports/m22/M0-baseline-audit.md` §3).

## 2. Why PlannerV2 decodes a FIXED two-node program, not an open-ended graph

A genuinely open-ended DAG decoder (variable node count, variable operand count, arbitrary reference
topology) is the most general solution, but nothing in the M3 dataset exercises it: a direct count
over all 15,010 generated rows (`training/nla/m22/data/*.jsonl`) found

- **at most 2 "compute" nodes** in any plan (everything beyond a `literal`) — 11,850 rows have 1,
  3,160 rows have 2, 0 rows have more;
- **at most 3 operand references** on any single node (`fractionOf`'s base/numerator/denominator,
  `mean`'s 3 values);
- the **result node is always the LAST declared compute node** — confirmed true of all 15,010 rows,
  not merely assumed;
- when a plan has 2 compute nodes, the second node's non-literal operand (if any) always references
  exactly the FIRST compute node, never anything else — also confirmed true of all 15,010 rows.

Building a decoder general enough to emit arbitrarily deep/wide graphs the dataset itself never
produces would spend parameters and training signal on a capability nothing can supervise, and would
make the output space harder to learn with no compensating benefit this milestone. PlannerV2 instead
decodes exactly:

- **node1**: an op (from the full 14-op vocabulary) with up to 3 operand pointers, each a bilinear
  pointer (PlannerV1's own mechanism, see below) over the already-identified number-span candidates
  only — node1 cannot reference anything that doesn't exist yet.
- **node2** (only materialized when a `numCompute` head predicts 2): an op with up to 3 operand
  pointers, but now each pointer's candidate set is EXTENDED by one column representing "node1's own
  output" — this is the reusable-slot mechanism. `ratio_share`'s gold plan is the concrete motivating
  example (already tested in `tests/nla-m22-ast.test.ts`): literal `a` is read by BOTH node1
  (`whole = a + b`) and node2 (`fractionOf(total, a, whole)`), and node2's `denominator` operand must
  point at node1's output while its `numerator` operand points at a literal — i.e. two different
  operand roles across two different nodes needing access to overlapping and non-overlapping sources.
- The result node is always whichever compute node is last (no separate "which node is the result"
  head is needed, since this is true of every family by construction).
- Two small categorical side-heads — `percentChange`'s `direction` (increase/decrease) and
  `speedDistanceTime`'s `solveFor` (speed/distance/time) — decoded per-node since either node could
  hold either op.

This is an explicit, documented scope decision: a plan deeper than 2 compute nodes is out of
PlannerV2's decodable space this milestone. Extending it (a hypothetical `node3`) would reuse the
exact same mechanism — number spans + node1's output + node2's output as node3's candidate set — not
require a redesign.

MathBrainV2's M3 dataset also contains **no `needs_clarification`/`unsupported` rows at all**
(`reports/m22/M3-dataset-report.md` §7), so PlannerV2 has no status/abstention head, unlike PlannerV1
— a declared scope boundary (this mission's AST/DAG-execution layer), not an oversight.

## 3. What is reused from PlannerV1, and what is genuinely new

Reused verbatim in spirit (same encoder contract, same mechanism, generalized candidate set):

- Frozen 384-dim E5-small encoder, read-only (never back-propagated through — not even
  differentiable from Python, so this is architecturally guaranteed, not a config flag).
- `projection` (Linear+GELU+LayerNorm) → bidirectional GRU `context` contextualization.
- Sentence pooling: `cat(sequence[:, 0], mean-pool)`.
- The bilinear pointer mechanism itself: a learned per-role query scored against contextual
  embeddings of candidate number spans (`slot_query`/`slot_bilinear` in PlannerV1, generalized to
  `node{1,2}_operand_query`/`node{1,2}_operand_bilinear` here).
- The "attend over a node's own pointer distribution to build a soft operand-context embedding"
  trick PlannerV1 used to condition its per-step operation head — reused here to build node1's
  OUTPUT EMBEDDING (the thing node2 gets to point at): `node1_output_embedding =
  node_output_proj(cat(op_embedding[node1's softmax'd op], attention-weighted average of node1's own
  operand candidate embeddings))`. Node1 does not need to be numerically EXECUTED to be pointed at —
  its contextual representation is already differentiably available right after its own head runs.

Genuinely new:

- A 14-op classification vocabulary (vs. PlannerV1's fixed 4) with per-op operand ARITY and FIELD
  NAMES (`OPERAND_FIELDS` in `m22_model.py`, mirroring `operandRefs()` in
  `src/lib/nla/m22/plan-verifier.ts` — see `reports/m22/M2-ast-dag-report.md`'s bug-fix note for why
  this field-order table is hand-duplicated here rather than re-derived by a second heuristic).
- The extended candidate column for node2 (number spans + node1's output), the actual reusable-slot
  mechanism this whole milestone exists to add.
- Two small per-node categorical heads (`direction`, `solveFor`) absent from PlannerV1 entirely.
- `decode_plan()` emits a REAL `MathPlanV2`-shaped dict (`{nodes: {...}, resultNode, expectedOutputType}`)
  directly consumable by `src/lib/nla/m22/plan-verifier.ts`/`plan-to-program-ir.ts` — not a
  PlannerV1-style flat step list requiring a different decode/compile path downstream.

## 4. Parameter count

```
$ python3 -c "import m22_model as mm; print(mm.PlannerV2().parameter_report()['total'])"
1316816
```

1,316,816 total/trainable parameters — inside the mission's declared 1.2M-1.5M target band, and
~3.57× PlannerV1's measured 368,760 (`reports/m22/M0-baseline-audit.md` §3). Per-head breakdown
(`parameter_report()['perHead']`):

| Component | Parameters |
|---|---|
| `projection` | 86,688 |
| `context` (BiGRU) | 370,560 |
| `node1OperandBilinear` | 307,203 |
| `node2OperandBilinear` | 307,203 |
| `nodeOutputProj` | 205,760 |
| `node1OpHead` | 8,974 |
| `node2OpHead` | 13,454 |
| `opEmbedding` | 4,480 |
| all other small heads (output type, numCompute, direction×2, solveFor×2) | ~12,544 |
| operand query vectors | 1,920 |

The two operand bilinear scorers (one per node) and the shared encoder context dominate the budget,
consistent with PlannerV1's own profile (its `slotBilinear` was similarly its largest single
non-encoder component).

## 5. Verification performed this milestone

- Forward pass smoke test: a batch of synthetic `[hidden, mask, slot_pool, slot_mask]` tensors through
  `PlannerV2.forward()` produces all 10 declared output tensors at the expected shapes
  (`node1OperandScores`: `[B, 3, MAX_NUMBERS]`, `node2OperandScores`: `[B, 3, MAX_NUMBERS+1]` — the
  `+1` being the node1-output candidate column).
- `decode_plan()` smoke test on the same synthetic batch: produces valid `MathPlanV2`-shaped output
  for every op class, including a genuine fan-out case where node2's operand references `"n1"` (the
  node1 output column winning the pointer for one of node2's roles) rather than only ever pointing at
  literal spans — confirming the reusable-slot mechanism is wired correctly end to end before any
  training data was involved.

## 6. Errata — a real `decode_plan()` bug found and fixed during M6

While training-diagnosing an apparent model failure (see `reports/m22/M6-training-report.md` §4), a
genuine bug was found in `decode_plan()`'s node construction, not in the learned weights: the original
code created a `lit{slot}` literal node for **every** available number span
(`for slot in available_numbers: nodes[f"lit{slot}"] = ...`), not only for the spans a compute node
actually references. `m22_dataset.evaluate_plan_v2` (the same from-scratch DAG evaluator the dataset
was triple-verified with) evaluates every node present in the `nodes` dict — including ones
unreachable from `resultNode` — and deliberately raises if a literal node grounds to a `YEAR`-kind
distractor span (that check exists to catch a plan that actually *uses* a distractor as an operand).
Because `decode_plan()` always materialized a literal node for the `YEAR` distractor span too, even
though no compute node ever pointed at it, **every decoded plan for a row containing a YEAR distractor
unconditionally failed execution**, regardless of whether the model's own op/operand predictions were
correct. This was diagnosed down to the root cause (not worked around) using only `train`/`validation`
data — see `reports/m22/M6-training-report.md` §4 for the full diagnostic trail — and fixed by building
`lit{slot}` nodes lazily, only for slots an actually-built compute node references
(`ensure_literal()` in the current `decode_plan()`). This was a decode-time correctness bug, not a
representation-ceiling issue; fixing it (with no change to any learned weight) raised measured
validation `finalAnswerAccuracy` from 0.3289 to 0.4921 on the existing seed-17 checkpoint alone.
