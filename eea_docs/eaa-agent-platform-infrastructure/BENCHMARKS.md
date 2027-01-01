# EAA-Bench v1.0.0

## Scope and scientific interpretation
This is an independent **baseline evaluation foundation**, not evidence that EAA has learned, reasons generally, acquires skills, or retains neural capabilities. All executable policies are non-neural. A shortest-path policy sees the public grid and is expected to perform well. Random performance is a lower bound. No-memory and memory-enabled currently share a fixed action policy; retrieval is auditable in Studio but is not used by this policy. Equal results are expected and do not establish a memory benefit.

## Six protocols
| ID | Target | Implemented baseline protocol | Not demonstrated |
|---|---|---|---|
| B1 | Novel tasks | Seeded unseen obstacle layouts | General language or out-of-distribution neural reasoning |
| B2 | Skill transfer | Same resource/navigation policy on new layouts | Learned skill transfer |
| B3 | Tool learning | Explicit arithmetic/action contract compliance | Learning a new tool from examples |
| B4 | Environment shift | Obstacle inserted after fourth action, policy replans | Neural adaptation |
| B5 | Skill composition | Collect a resource then navigate to target | Acquired skill composition |
| B6 | Continual learning | Unchanged policy repeated on old tasks | Retention after actual learning |

Each evaluation runs five tasks, at most 64 actions each. MiniWorld starts with 64 energy. B3 uses deterministic arithmetic generated from the task seed. The suite is intentionally small for a two-core CPU and is not a statistically conclusive benchmark.

## Dataset separation
`SPLITS` in `src/lib/eaa/evaluation.ts` partitions seed namespaces:
- Development: offset 0, caller base seed 0–9999.
- Validation: offset 100000.
- Frozen public audit: offset 200000; **canonical base seed 42 only**.
- Procedural: offset 300000.

Task i uses `base + offset + i*10007`, i=0..4. Namespaces do not overlap for allowed base seeds. `benchmarks/manifests/frozen-v1.json` freezes version, concrete seeds, count and limits. Never modify it in place; version new tasks. Evaluation results live in their own table and do not become runtime episodes or development exports. The frozen set is **public**, not hidden. Procedural evaluation has a separate namespace but visible generation logic. A genuinely secret remote evaluator is not implemented. Before future training, add content-level deduplication and maintain independent manifests; seed separation alone cannot prove semantic non-overlap.

## Metrics
- Task success rate: verified successes / tasks.
- Tool usage accuracy: non-error tool calls / attempted calls. Movement into obstacles is an error; it is not a claim about semantic tool choice.
- Steps: mean attempted tool actions per task.
- Latency: measured total suite wall time in milliseconds; excludes database persistence and artificial Studio visualization delays.
- Resource consumption: nonnegative Node heap delta during evaluation, not per-model peak RSS or hard compute isolation; garbage collection can distort it.
- Failure rate: 1 − success rate.
- Unseen task generalization: B1 outcome fraction, only under the declared procedural layout distribution.
- Old task retention: B6 unchanged-policy outcome fraction. This is a **pre-learning reference**, not post-learning retention evidence.
- Sample efficiency and skill reuse rate: **null**, because no learning and no dynamic library invocation are instrumented. Null is not zero.

## Baselines and conditions
Random, Rule-Based, No-Memory and Memory-Enabled are callable; future neural agents are unavailable. The comparison API uses exactly the same suite, split, task seeds, tool schemas and step limits for selected baselines. No-memory/memory-enabled benchmark calls have no persistent retrieval fixture; this is explicitly not a memory ablation experiment. Future memory ablations need frozen memory snapshots and controlled ingestion conditions: none, episodic, episodic+semantic, memory+skills, memory+skills+authorized neural learning.

## Reproduce
UI: Benchmarks → Run evaluation → choose baseline, suite(s), split and seed. The result inspector/export includes version, task outcomes and metrics. Models → Compare agents runs equivalent validation conditions.

API: POST `/api/studio` with action `benchmark`, adapters (up to 4), suites (up to 6), seed and split. Example values: rule-based, B1, 42, validation. Only local fixed policies execute. Actual task outcomes, success, steps and tool accuracy should reproduce; latency and memory should not be asserted equal. `npx tsx --test tests/foundation.test.ts` includes determinism and all-six-suite checks.

## Future evaluation requirements
Expand task distributions; add per-task expected answers and adversarial contracts; freeze skill and memory snapshots; implement true before/after learning retention, hidden evaluation, confidence intervals over multiple seeds, sample-efficiency curves, policy checkpoints, data lineage, and hardware-aware resource sampling. Pre-register target metrics before opening a final test set. Never infer an intelligence hierarchy from model parameter count.
