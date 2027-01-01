# EAA architecture — implemented Foundation state

> **Scoped research update:** Flash Gen1 MiniWorld evaluation measured 88% mean task success versus 100% for Rule-Based, and Pro Gen1 measured 92% mean / 40% minimum-group success versus the same baseline (despite 97.31% action accuracy). Both failed their task gates. At the operator's explicit request, Pro is now bundled and exposed only through an opt-in experimental MiniWorld pointer; neither Pro nor Flash Gen1 is default or production-promoted. The separate Flash Gen2 typed-task pilot passed its registered public frozen gate and has an opt-in experimental pointer; it missed one solvable MiniWorld case and is not a natural-language model. Rule-Based remains default, Studio/API training remains locked, and no production deployment has occurred. See `docs/GEN2_AUDIT_AND_DESIGN.md`, `EXPERIMENTS.md` and `training/README.md`.

## Stack and boundaries
Next.js 16 App Router, React 19, TypeScript, Tailwind 4/custom CSS, self-hosted Inter, PostgreSQL via Drizzle. Node.js 22 server. Production inference has no Python, GPU, external inference API or neural-framework dependency; scoped NumPy training runs locally and the small policies use custom TypeScript inference. Lucide supplies UI icons. The existing database client and health endpoint remain intact.

```
src/app/page.tsx                     Studio entry point
src/app/api/health/route.ts          Existing database healthcheck
src/app/api/studio/route.ts          Read model; validated command gateway
src/app/api/runs/route.ts            Create/list persistent or temporary executions
src/app/api/runs/[id]/route.ts       Read/control persistent runs or read temporary runs
src/app/api/docs/route.ts            Strict document allowlist
src/components/eaa/studio.tsx        Navigation, search, docs, notifications
src/components/eaa/dashboard.tsx     Actual metrics/trace history/chart
src/components/eaa/workspace.tsx     Solver, trace inspection, MiniWorld
src/components/eaa/research.tsx      Models, memory, skills, settings
src/components/eaa/evaluation-pages.tsx Evaluation, comparison, experiment UI
src/lib/eaa/contracts.ts             Stable typed interfaces and registry metadata
src/lib/eaa/adapters.ts              Non-neural baselines, typed Gen2 prototype, and gated Gen1/Gen2 policies
src/lib/eaa/gen2.ts                   eaa-gen2-task-v1 validation, structured features, guarded workflows
src/lib/eaa/gen2-policy-model.ts      Checksummed Flash Gen2 checkpoint and evaluated-pointer gate
training/scripts/*_gen2.*            Independent dataset generation, NumPy training, and frozen evaluation
training/experiments/flash-gen2-evaluation.json    Reviewed Gen2 frozen-set report and failure trace
src/lib/eaa/runtime.ts               Persistent task normalization, scheduling, lifecycle, traces
src/lib/eaa/local-preview-runs.ts    Bounded process-memory execution without database writes
src/lib/eaa/local-preview.ts         Temporary preview read model and checkpoint status without DATABASE_URL
src/lib/eaa/policy-model.ts           Checksum-verified selected/experimental MiniWorld model inference
src/lib/eaa/tools.ts                 Extensible permission/validation/timeout router
src/lib/eaa/calculator.ts            Bounded recursive-descent parser, never eval
src/lib/eaa/documents.ts             Static-path allowlisted public documentation
src/lib/eaa/environment.ts           Seeded MiniWorld and shortest-path policy
src/lib/eaa/evaluation.ts            Independent EAA-Bench generator and metrics
src/lib/eaa/skills.ts                Restricted procedure validation and fixture runner
src/lib/eaa/studio.ts                Persistent read model and research commands
src/lib/eaa/datasets.ts              Checksummed development-only exports
src/lib/eaa/training.ts              Inactive training contract and unconditional lock
src/db/schema.ts                    All persistent tables
training/configs/                    Inactive template, not executable training
benchmarks/manifests/                Versioned frozen public audit manifest
```

## Agent execution
Task input → normalized `TaskContext`/bounded `RunConfig` → database queued run → Next `after()` schedules the single-process worker → adapter action → permission/schema checked tool router → public environment/tool observation → next action → explicit verification → terminal run + episode.

The process-global active set permits **one** persistent worker. Queued runs wait at most 60 seconds. Execution limits are max 100 tool steps and max 60 seconds; saved settings may lower these. Paused time counts against the deadline. Pause/resume/cancel are durable states checked between actions. Tool calls use deadlines and cancellation signals. Existing tools are bounded/cooperative, not arbitrary user code. A server crash does not resume in-memory environments: old queued/running/paused leases are marked failed after 150 seconds and partial traces remain.

When `DATABASE_URL` is absent, `/api/runs` uses `local-preview-runs.ts` instead of the database runtime. It accepts Rule-Based, Random, No-Memory, Flash/Pro Gen1 only for explicit Simulation tasks in MiniWorld, and Gen2 prototype/Flash Gen2 only with a validated typed task schema; Advanced and persistent-memory adapters are rejected. Runs are synchronous, limited to one active execution, 40 steps and 30 seconds; up to eight run payloads remain in process memory for at most ten minutes so the active UI can retrieve its trace. They are not listed as history, written to disk/database, or available for pause/resume/cancel. Settings, memory, experiments, benchmarks and other persistent Studio commands remain disabled. Rule-Based stays default. Flash and Pro Gen1 are opt-in experiments only; Pro's 92% mean / 40% minimum-group result remains visibly below the 100% Rule-Based baseline. Flash Gen2 is also opt-in experimental after its registered pilot gate; it accepts typed schemas only and has one disclosed MiniWorld miss. Rule-Based remains default. This is not a general-purpose LLM/chat integration. Process restarts or different server instances may lose the temporary run immediately.

`after()` is suitable for this persistent Node deployment, not a durable distributed job queue. Multi-process/serverless deployment requires a transactional queue/worker lease and persistent environment snapshots. There is no process migration, automatic retry, hidden chain-of-thought access or neural-weight update.

## Model adapter
`ModelAdapter.infer(InferenceInput)` returns a structured tool action or explicit final result. Input includes public observation, task context, permission-filtered tools, explicitly retrieved memory and step count. Action summaries are observable policy descriptions, not inaccessible internal neural computations. Neural availability is server-enforced by `policy-model.ts`: architecture and metadata are checked on discovery and the weights' SHA-256 is verified when inference loads them. Flash Gen1 has 999,991 counted parameters and is available only as an opt-in experimental MiniWorld policy after failing its task-success gate (88% vs 100% Rule-Based). Pro Gen1 has 10,000,951 parameters; its 92% mean / 40% minimum-group task success also failed the 100% baseline gate. Its explicit experimental pointer and best checkpoint are bundled for opt-in MiniWorld inference only. Rule-Based remains default; neither model is production-promoted. Flash Gen2 is a separate 99,720-parameter `[256, 256, 128, 8]` classifier for eight action classes over the validated 256-value `eaa-gen2-task-v1` state. Its typed tool arguments still come from guarded TypeScript workflow code; it does not parse language or generate answers. The public frozen pilot passed its pre-registered gates (99.615% action accuracy, 99.556% success on teacher-solvable tasks, 100% valid tool calls) and missed one solvable MiniWorld task; the report is `training/experiments/flash-gen2-evaluation.json`. It is available only through its separate experimental pointer. Advanced, tokenization, language inference, and general reasoning remain unimplemented. Full dataset provenance and evaluation scope: `docs/GEN2_AUDIT_AND_DESIGN.md`.

Rule-based and no-memory use the same deterministic calculator/shortest-path policy; no-memory forbids retrieval. Memory-enabled adds auditable retrieval in the runtime, but its action policy does not use retrieved records to improve outcomes. Random uses seeded movement and reports non-environment tasks unsupported. Comparison does not imply learning.

## Tools and security
Register a `ToolDefinition` with unique name, description, input/output schema, permission, timeout, validator, and asynchronous implementation. Agent Core does not change. The router enforces registration, permission, argument validation, deadlines and cooperative cancellation. Output schemas document contracts; there is no generic JSON-schema output validator yet.

Implemented: calculator, verify, simulator, memory_search, file_reader. File reader can read only six named public Markdown documents, at most 32,000 characters; `.env`, arbitrary paths and traversal are rejected. Calculator allows only bounded arithmetic tokens, no `eval`/Function/process APIs. Simulator operates only an injected environment. No shell, network tool, Python, arbitrary executable skills or external side effects exist. Adding side effects requires a separate reviewed explicit approval flow; the current system cannot approve arbitrary side effects.

Trusted-local deployment only: no login, RBAC, tenant isolation, rate limiting, or robust production CSRF/authentication layer. Requests marked cross-site are rejected, but this is not a substitute for authentication. Never expose secrets to tool/model context. Resource charts are host load and Node RSS, not per-model memory or hard OS quotas. Two-core efficiency is a scheduling budget, not CPU affinity or cgroups.

## Environment
`Environment`: reset, observe, step, is_terminal, get_result, get_reward. MiniWorld v1 is 7×7, seeded interior obstacles, an agent at (0,6), target at (6,0), two resources, energy, optional resource objective, step limit, and an explicit obstacle shift. Observations are deep copies. Public shortest-path baseline replans from the current grid. Actions include inspect/search/move/collect/calculate/combine/verify. Calculate in the world is an observation action, not a symbolic engine. Combine consumes two resources for energy. Unknown/blocked actions have errors and costs. Future math/debugging/resource-management/multi-agent adapters implement the same model-independent interface; they are not implemented now.

## PostgreSQL memory and research data
- `eaa_runs`: immutable task/config + evolving status, public trace, result, steps, latency and reward.
- `eaa_memories`: working state/progress/recent actions; complete episodic execution records; semantic confirmed human-authored policy vs unverified hypotheses. Source run references are retained.
- `eaa_skills`: procedural definition, preconditions, schema, ordered local procedure, expected outcome, verification rules, limitations, fixtures, version history, status and lifetime fixture statistics.
- `eaa_benchmarks`: version, suite, split, adapter, seed, full outcomes and measured metrics.
- `eaa_experiments`: hypothesis, Flash plan, versions, memory condition, seeds, compute budget, baseline reports and blocked promotion decision.
- `eaa_settings`: local tool allowlist and execution bounds.

Skill statuses: candidate → tested/rejected → manual approved. An edit or rollback creates a new candidate version and clears current fixture evidence. Only calculator procedures with at least two fixtures can run in this phase. Test success is not sufficient proof of general correctness. Approved skills are stored but not automatically invoked by the fixed baselines.

Memory retrieval uses case-insensitive bounded substring queries, not embeddings. Working records archive at termination. Experience writes never touch model weights. Dataset export uses only Studio executions, excludes benchmark tables and reserved evaluation seeds, records an immutable checksum and remains explicitly development-only. Semantic leakage/deduplication and a full training ingestion pipeline remain future work.

## Independent evaluation and experiments
EAA-Bench calls environment/tools/adapters directly without inserting training episodes. Compare identical task seeds, splits, versions and limits. Outcome metrics reproduce; wall time and heap deltas do not. See BENCHMARKS.md. Flash failed its held-out task-success criterion (88% mean vs 100% Rule-Based) and is exposed only through an experimental pointer. Pro averaged 92% task success with a 40% minimum group versus 100% for the rule policy; it failed its criterion, opened no frozen tasks, and had zero strict baseline improvements. A later explicit operator request created an opt-in experimental Pro pointer for local MiniWorld inference; this is not production promotion. The separate Flash Gen2 public synthetic frozen evaluator measured 99.615% action accuracy, 99.556% supported-task success, and 100% valid tool calls; its preregistered gate passed but one solvable MiniWorld task failed. Gen2 is an opt-in typed-task policy, not a natural-language agent, and stays separate from Gen1/Pro results. Studio/API training stays locked; further weight updates need fresh authorization. Compute budgets are trainer-enforced logical limits, not hard OS quotas.

## Future learning boundary
`training.ts` remains fail-closed: `TRAINING_ENABLED` is false and the generic Studio trainer always throws `FOUNDATION_TRAINING_LOCK`. The local NumPy CLI completed scoped Flash Gen1 and explicitly authorized Pro Gen1 MiniWorld runs plus a separate Flash Gen2 typed-action pilot. Gen1/Pro reused checksum-verified MiniWorld data under their separate authorization; both failed task-success gates. Gen2 used its own typed-task data, architecture, checkpoint root and independent frozen evaluator; it passed the pre-registered pilot gate with one disclosed MiniWorld miss. All three are available only through explicit experimental pointers; Rule-Based stays default and no model is production-promoted. Further weight updates require fresh authorization and a newly frozen evaluation set. Inference remains separate from optimizer code.
