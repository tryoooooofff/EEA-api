# Flash Gen2 audit and structured-agent design

**State:** M1 audit, M2 design, M3 executable prototype, M4 dataset generation, M5 bounded training, and M6 independent frozen-set evaluation are complete on the active research branch. The registered gate passed, so Flash Gen2 has an **experimental-only** checkpoint pointer; Rule-Based remains default and there is no production promotion. The model is a learned typed-action classifier behind schema/permission guards, not a language model. This document is intentionally explicit about those limits.

## M1 — observed architecture and capability inventory

### Runtime and interfaces
- The product is a Next.js App Router / React / TypeScript Studio. Persistent runs use PostgreSQL through Drizzle and a one-worker, in-process execution loop. Without `DATABASE_URL`, the preview uses bounded process-memory runs and does not persist history. The client presents task, category, constraints, and optional structured JSON; the task text is not semantically interpreted by the existing fixed adapters.
- `ModelAdapter.infer()` receives an observation, task/category/config, tool schemas, memory records, and a step index. It returns either a typed tool action or a finish action. Tool execution is separate: the permission/schema/timeout `ToolRouter` calls one of five local tools. The runtime records returned decisions, calls, results, environment observations, verifications, and final status separately.
- There is no tokenizer, language model, general-purpose text-generation API, Python process, external search provider, code executor, or symbolic algebra engine in this repository. `advanced` is an unavailable model slot, not a loaded model.

### Existing model and training state
| Component | Actually implemented | Boundary |
|---|---|---|
| Rule-Based adapter | Bounded explicit arithmetic and deterministic shortest-path MiniWorld actions | Does not infer arbitrary intent or follow free-form constraints |
| Flash Gen1 | 200 MiniWorld features → seven action logits; NumPy behavior cloning; 999,991 parameters | MiniWorld-only; validation action accuracy is not task success |
| Pro Gen1 | Separate 10,000,951-parameter MiniWorld behavior-cloning experiment | Historical opt-in experiment only; not default or production |
| Random / No-Memory / Memory-Enabled | Named deterministic test baselines | Not neural reasoning or acquired skills |
| `training.ts` | Fail-closed Studio/API training contract | It remains locked; the independent local Gen2 CLI does not unlock API training |

Historical independent Gen1 evaluation remains unchanged: Flash achieved 88% mean task success (20% minimum group) versus Rule-Based 100%; Pro achieved 92% mean (40% minimum group) versus Rule-Based 100%. Both task gates failed. Their checkpoints, experiment identities, pointers, reports, and opt-in scope remain separate from Gen2.

### Existing tools and environment
| Tool | Real function | Limits |
|---|---|---|
| `calculator` | Safe recursive-descent arithmetic parser | Arithmetic only; no `log`, Python, or symbolic algebra |
| `verify` | Exact comparison of observed and expected JSON values | Does not reason about arbitrary prose |
| `file_reader` | Reads an explicit static allowlist of public repository documents | No arbitrary filesystem paths, external URLs, or private files |
| `simulator` | Applies bounded actions to MiniWorld | Only the local 7×7 environment |
| `memory_search` | Database-backed case-insensitive substring retrieval | Not embeddings; temporary preview returns no persistent memories |

Python sandbox, mathematical engine, Web Search, code execution, general-purpose data-analysis, writing, and document-generation tools are unavailable. MiniWorld supports seeded observations, actions, rewards, and terminal checks; deterministic shortest-path navigation is a rule baseline, not evidence of general intelligence.

### Domain truth table
- **Arithmetic:** executable through the bounded calculator; expected-value checks can use `verify`.
- **Question answering:** only bounded lexical evidence retrieval from explicitly selected public project documents. The output is a cited excerpt, not a generated explanation.
- **Files:** only static allowlisted public documentation reads and literal contains/not-contains checks.
- **MiniWorld:** executable using the simulator and its observed state; Gen1 remains MiniWorld-only.
- **Mixed tasks:** only the explicit typed document-check → arithmetic workflow in the prototype.
- **Web research, programming, arbitrary data analysis, unrestricted writing, and other mixed tasks:** unsupported; the typed interface returns an honest boundary without making a tool call.
- **Ambiguous tasks:** the schema may request clarification; no tool is called.

## M2 — Gen2 design

Gen2 is a new experiment and execution path (`flash-gen2` / `eaa-gen2-task-v1`). It does not reuse Gen1 weights, dataset bytes, experiment IDs, task labels, or promotion pointers. It preserves the shared, reviewed local tools and MiniWorld implementation.

1. **Typed intent boundary.** The request contains an explicit domain and discriminated goal. This implements a verifiable structured-task interface; it does not claim natural-language intent recognition or keyword routing.
2. **Finite policy actions.** The learned policy selects among four named tool classes and four terminal classes. TypeScript constructs arguments from validated fields. A precondition gate rejects an incompatible action rather than silently falling back to the expert.
3. **Actual feedback.** Each subsequent decision receives recorded tool history and updated environment observations. Failed QA retrieval can select the next user-listed document. MiniWorld routing is recalculated from the latest public observation. Tool execution failure, simulator/environment outcome, and objective verification are distinct trace facts.
4. **No hidden reasoning.** The trace displays the action actually returned, its typed source/goal/phase/reason code, tool execution status, feedback, and verification method. It does not present a fabricated chain of thought.
5. **Separate research lifecycle.** Gen2 has its own pre-registered plan, task schema, feature/action contract, development/validation/frozen files, trainer, checkpoint root, evaluator, report, and optional experimental-only pointer. Rule-Based remains the default. No model becomes available before independent evaluation.

## M3 — executable prototype now in the codebase

`src/lib/eaa/gen2.ts` validates the typed schema, derives a 256-value structured decision state, and runs bounded workflows. The deterministic prototype adapter is named **Structured Gen2 prototype**. The neural `Flash Gen2` adapter uses its separate checksummed checkpoint; after the independent pass documented below it is available only as an opt-in experimental adapter.

Implemented typed tasks:
- `math.calculate`: calculator call, inspect the returned value, and optionally verify an explicit expected value.
- `qa.find_evidence`: read one to three explicitly selected allowlisted documents; rank sentences by lexical overlap; if no evidence is found, record an adjustment and try the next selected source. It does not synthesize an answer.
- `files.document_contains`: call the real reader, then call the verifier with the observed boolean and explicit expected boolean.
- `miniworld.reach_target`: call the real simulator with a shortest-path action derived from the latest observation; terminal outcome is decided by the environment, not assumed by the model.
- `mixed.document_and_calculate`: read a document, verify its condition, calculate an expression, and optionally verify the expected number.
- Unsupported and ambiguous domains: finish with an explicit capability boundary or clarification, without calling tools.

Strict input validation rejects unknown fields, domain/goal mismatches, and non-allowlisted paths. Missing tool permissions fail closed. Only the supported typed workflow is implemented; arbitrary task decomposition is not.

## M4 — generated trajectory dataset

The independent generator is `training/scripts/generate_gen2.ts`; it invokes the actual TypeScript expert, calculator, verifier, allowlisted file reader, and MiniWorld simulator. It creates synthetic typed tasks rather than ingesting user data. Each example stores a feature vector, action label, domain/goal/phase, scenario group, split, and provenance. Scenarios exercise successes, explicit mismatches, division-by-zero tool failures, no-evidence retrieval/adjustment, missing permissions, unsupported/ambiguous tasks, and MiniWorld feedback.

The active dataset is `training/artifacts/flash-gen2-20261123-audited/` (ignored by Git), aggregate SHA-256 `a4d727ad3ebee6104a6e79e6ea8d4351b503da9ac22c9bb2b1586ab94d3bce75`. It contains 1,036 de-duplicated development decisions, 1,040 validation decisions, and 1,040 frozen decisions. Each split generated 420 typed scenarios; 1,637/1,641/1,641 raw teacher decisions yielded 601 exact duplicate vectors removed per split and 185 task groups represented in retained rows. The full 420 frozen tasks and decision/tool-feedback trajectories remain in `frozen-tasks.json` (2,457,978 bytes; SHA-256 `ff94e00c35eda95553df6655c6e48a5376c8b5e1ea352be75ba4d492e596549c`). Tool feedback is summarized without copying entire file contents; MiniWorld observations, verification values, file hashes, errors, decisions, and adjustment codes remain auditable. An independent re-read verified file and aggregate checksums, 256 finite features, no within-split duplicate vectors, no label conflicts, zero exact feature overlap, and no scenario-group overlap. Development/validation/frozen seeds (100–159 / 3000–3059 / 6000–6059) and max-step-budget ranges (26–30 / 31–35 / 36–40) are disjoint. Semantic/near-duplicate analysis was not performed; the set is procedural and public, not hidden.

**Dataset limitation identified in the opened-set postmortem:** `generate_gen2.ts` removes simulator permission for MiniWorld indexes divisible by 15, while `requireResource` is true for indexes divisible by 3. Thus all four no-simulator cases per 60-task split are also resource-required; only 16 of the 20 resource-required initial states per split have simulator permission. This couples two distinct task properties in the negative-label examples and may encourage a spurious `finish_failure` association. It does not prove the cause of the frozen miss, but is a concrete coverage/confounding risk to address only in a freshly authorized experiment with a new independent holdout. Do not alter this opened dataset or tune the current checkpoint against it.

The trainer reads only development and validation JSONL; it does not open `frozen.jsonl` or `frozen-tasks.json`. The separate evaluator verifies the frozen task-file checksum and reads frozen decisions/tasks only after training. The generator log is `training/logs/flash-gen2-data-20261123-audited.log`. A first-generation attempt failed its exact-feature-overlap guard and was not trained on; the corrected audited run above is the only run used for the pilot.

## M5–M7 — training, independent evaluation, and current status

- **M5, bounded Flash Gen2 pilot:** `training/scripts/train_gen2.py` trained the 99,720-parameter `[256, 256, 128, 8]` NumPy policy. Run `flash-gen2-20261123T211705Z-audited`, seed 42, 2 CPU threads, no GPU, 900-second configured ceiling; early-stopped after epoch 42 and selected epoch 27 on validation (99.7115% action accuracy; 1.181 seconds reported compute). The best checkpoint SHA-256 is `ca050cd8ab1433afbefb7863695ea22be3d6bc7ea4feb9d4c00a2c3e86ad2a9e`, under `training/checkpoints/flash-gen2/flash-gen2-20261123T211705Z-audited/best-epoch-0027/`. The trainer loaded only development/validation; its report explicitly says `frozenDataLoaded: false`. Training report and metrics are in that ignored run directory.
- **M6, independent frozen evaluation:** `training/scripts/evaluate_gen2.ts` verified dataset and frozen-trajectory hashes and evaluated all 1,040 decision labels plus 420 complete tasks after training. Results: frozen decision accuracy **1,036/1,040 = 99.615%**; task success **224/225 = 99.556% of teacher-solvable tasks**; outcome fidelity **419/420 = 99.762%**; tool-call validity **1,208/1,208 = 100%**; unsupported handling **60/60**; ambiguous handling **60/60**; QA fallback workflows **30/30**, covering **45/45** individual source-adjustment transitions. The corrected evaluator v2 measures QA fallback by reproducing the teacher's adjustment/call transitions and matching terminal outcome, not by incorrectly requiring every no-evidence task to succeed.
- The pre-registered gates passed: ≥95% frozen decision accuracy, ≥90% supported-task success, 100% valid tool calls, and correct unsupported/ambiguous handling. **One failure remains:** `frozen-miniworld-0048` (seed 6048) was teacher-solvable but Flash Gen2 selected `finish_failure` at step 0, before making any tool call. The registered feature vector includes simulator permission, a live nonterminal 7×7 observation, and the resource-required objective; the simulator is permitted. The teacher then uses the TypeScript shortest-path workflow: north, north, east, collect, north ×4, east ×5, and reaches `(6,0)` with one resource after 13 moves. The checkpoint's step-0 probabilities were 77.56% `finish_failure` and 22.37% `tool_simulator`; no simulator/tool failure occurred because the model never called it. This is a false-refusal/class-selection miss, not evidence of failed path planning. The dataset-generator confound noted in M4 is a plausible contributor, but one opened-set failure cannot establish causation. Preserve the full teacher/model trace in `training/experiments/flash-gen2-evaluation.json` → `failureCases`; do not retune against this public frozen set. MiniWorld action accuracy is 750/754 (99.47%); that result is not hidden by the aggregate score. Passing the pilot gate created only `training/checkpoints/flash-gen2/experimental.json` (release status `experimental`). Flash Gen2 is available only as opt-in experimental in Studio; Rule-Based remains default, and there is **no production promotion**.
- **M7, observability:** Studio traces include actual decision evidence, tool calls/results, plan-adjustment events, environment observations, and verification. Missing MiniWorld simulator permission now fails closed without creating an environment or tool call. The evaluation report records the failure case and per-domain results; the checkpoint pointer remains separate from Gen1 and Pro Gen1.

## Dark interface
The existing responsive UI structure is retained. The single global stylesheet remaps explicit light backgrounds, foregrounds, borders, tables, forms, dialogs, world cells, status cards, and charts to a dark palette; native controls use `color-scheme: dark`. No inverted-filter trick is used. The primary research accent remains purple. Dark-theme parser tests pass, and the 3001 Next.js preview remains live. Automated browser screenshots/visual regression could not yet be run because Chromium was absent in the prior check; therefore visual appearance and human contrast have not been signed off. Production deployment and database-backed integration remain unverified.
