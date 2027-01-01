# EAA — canonical operational manual for future agents

**Read this entire file before changing the repository or conducting experiments.**

> **MANDATORY COMPLIANCE:** All agents working on any branch or task in this repository MUST follow **Section 14 — MANDATORY REPOSITORY-WIDE POLICY: Git Integrity, Pre-Merge Verification & Permanent Artifact Preservation** (including Pre-Work Inspection, Git Source Preservation, Mandatory GitHub Release Publication for Binary/Versioned Research Artifacts, SHA256 Manifests, Clean-Directory Release Download Verification, Pre-Merge Checklist, Strict Merge Gate, Frozen Asset Protection, and Final Preservation Report).

## 1. Project identity and immutable foundation restriction

Project: **Experience-Adaptive Agent (EAA)**. Engine: **EAA Engine**. Interactive platform: **EAA Studio**. Simulation framework: **AgentLab**. Evaluation framework: **EAA-Bench**.

Research objective: study learning through interaction/feedback, multi-step problem solving, approved tools, reusable skills, transfer, generalization, continual learning and retention. These are research goals, not capabilities established by the current implementation.

**Current phase: FOUNDATION plus completed, narrowly scoped local research experiments.** Flash Gen1 MiniWorld training/evaluation is complete under `training/experiments/flash-gen1-plan.json`; its checkpoint is opt-in experimental after failing task-success (88% mean vs 100% Rule-Based). Pro Gen1 is complete under `training/experiments/pro-gen1-plan.json` (97.31% full-validation action accuracy; 92% mean / 40% minimum-group task success vs 100% Rule-Based). Pro failed its task gate; its epoch-15 weights were bundled at the operator's explicit request for opt-in MiniWorld inference only. A separate Flash Gen2 typed-task pilot is also complete: 99,720 parameters, 99.7115% validation action accuracy, 99.615% public frozen action accuracy, and 224/225 teacher-solvable task success; one solvable MiniWorld task was falsely rejected before its first tool call. The pre-registered pilot gates passed, so a separate experimental pointer exists, but Rule-Based remains default and **no model is production-promoted**. Gen2 uses a separate schema, dataset, checkpoint root and evaluator; never mix its history, weights, metrics or identity with Gen1/Pro. Its public frozen set has been opened; do not tune on it. Further Gen2/Gen1/Pro weight updates need fresh authorization and a newly frozen independent holdout. General pretraining, natural-language reasoning, RL, Advanced training and Studio/API training remain unauthorized. Do not claim general reasoning or learned intelligence from these action-prediction experiments.

Targets, not verified architectures:
- **Flash: 1M parameters**, rapid experiments and efficient learning; first scale for research hypotheses.
- **Pro: 10M parameters**, more complex reasoning/skill-acquisition experiments after justified Flash evidence.
- **Advanced: 100M parameters**, larger generalization/world-model research only after scientific/compute justification.

These scales do not imply an intelligence ranking. Flash Gen1 has a verified feed-forward architecture `[200, 1024, 512, 518, 7]` with 999,991 parameters; Pro Gen1's research architecture `[200, 2048, 2048, 2048, 582, 7]` counts 10,000,951. Flash Gen2 is a separate 99,720-parameter `[256, 256, 128, 8]` typed-action classifier, not the Flash Gen1 architecture or checkpoint. All three learned policies are opt-in experimental; Rule-Based remains default. Pro's pointer/weights ship for local preview inference only. There is no tokenizer, language model, free-form reasoning, or production promotion. Advanced remains a target only.

## 2. Inspect before acting

1. List the repository and read README.md, ARCHITECTURE.md, BENCHMARKS.md, EXPERIMENTS.md, ROADMAP.md and docs/IMPLEMENTATION_REPORT.md.
2. Read package.json, schema/client/config, all affected runtime modules, tests and the existing operational state.
3. Search for instruction files, weights/checkpoints, datasets, experiment reports and active jobs. Preserve them; the original inspection found none, but that may have changed.
4. Check current Node/dependency versions, CPU/memory and database connectivity. The host initially exposed four logical CPUs and ~3.9 GB RAM; **design budget remains two CPU cores** and one active execution.
5. Run baseline tests before modification. Diagnose actual failures rather than rewriting architecture reflexively.
6. Produce a targeted plan and preserve functional implementations, data and negative results. Avoid adding frameworks or paid services.

## 3. Current stack and repository map

Next.js 16 App Router, React 19, strict TypeScript, PostgreSQL through Drizzle, Tailwind/custom CSS, local Inter font, Lucide icons. Node 22. No Python runtime, neural library or external AI API is required. `tsx` runs tests; Playwright supports browser tests.

- `src/app/page.tsx` renders Studio; layout owns metadata and self-hosted font.
- `src/components/eaa/studio.tsx`: responsive shell, nine pages, query-string navigation, command search, documentation and notifications.
- `dashboard.tsx`: actual totals, charts, recent runs and local resource observations.
- `workspace.tsx`: task forms, baseline availability, trace/result/config, persistent history or no-history temporary mode, MiniWorld.
- `research.tsx`: model registry, memory explorer, restricted skill library and settings.
- `evaluation-pages.tsx`: controlled comparisons, benchmark suites/reports and experiment plans.
- `src/lib/eaa/contracts.ts`: stable runtime/tool/environment/model/memory/config types and metadata.
- `adapters.ts`: fixed policies plus separate checksum-gated Flash/Pro Gen1 MiniWorld and Flash Gen2 typed-task experimental adapters; Advanced remains unavailable.
- `gen2.ts`: `eaa-gen2-task-v1` validation, 256 structured features, fixed workflows and typed action guards.
- `gen2-policy-model.ts`: separate `[256, 256, 128, 8]` checkpoint reader and evaluated experimental-pointer gate for Flash Gen2.
- `runtime.ts`: persistent task normalization, one-worker execution, lifecycle checks, trace and episode persistence.
- `local-preview-runs.ts` and `local-preview.ts`: bounded process-memory task runs and an empty workspace payload when `DATABASE_URL` is absent. No run history or other state is persisted.
- `calculator.ts`: bounded arithmetic parser, no eval.
- `documents.ts`: explicit literal-path public document readers; bounded deployment tracing and no arbitrary filesystem paths.
- `tools.ts`: registry, permissions, validators, deadlines, cooperative cancellation, public-doc allowlist.
- `environment.ts`: MiniWorld and fixed shortest-path reference policy.
- `evaluation.ts`: model-independent baseline protocols and deterministic task namespaces.
- `skills.ts`: restricted calculator procedures and fixture verification.
- `studio.ts`: persistent read model/research command gateway/initialization.
- `datasets.ts`: immutable checksummed development-only experience exports.
- `training.ts`: future trainer/config/report contracts; unconditional training block.
- `src/db/index.ts`: existing PostgreSQL client; reads DATABASE_URL server-side.
- `src/db/schema.ts`: all `eaa_*` tables. Apply non-destructive changes through Drizzle after review.
- `src/app/api/{health,studio,runs,docs}/`: server-only access; dynamic run IDs are awaited promises under Next 16.
- `tests/`: pure, PostgreSQL, HTTP and browser verification.
- `benchmarks/manifests/frozen-v1.json`: canonical public frozen audit set; never train on it.
- `training/experiments/` and `training/scripts/`: separate pre-registered Gen1 and Gen2 research plans, dataset generators, local NumPy trainers, independent evaluators, and small result reports. Gen2's task/data/checkpoint/evaluation identity is isolated; large datasets stay gitignored, while trained NLA `.pt` checkpoints are explicitly authorized for GitHub Releases hosting and automated retrieval (`training/nla/m23-uir/ensure_release_weights.py`) instead of being restricted to local-only regeneration.
- `docs/GEN2_AUDIT_AND_DESIGN.md`: Gen2 scope, data/provenance, metrics, failure postmortem and dark-theme verification limits.

Do not create a second contradictory AGENT.md/agent instruction file. This lowercase `agent.md` is canonical.

## 4. Runtime and model adapter architecture

With PostgreSQL: task → normalized bounded configuration → durable queued run → `after()` scheduled worker → adapter action → router validation/permission → local tool/environment feedback → explicit verification → final run/working archive/episode. Without it, `/api/runs` uses a separate synchronous, process-memory preview path and writes no history.

`ModelAdapter.infer` receives public observation, task context (task/category/constraints/config), permission-filtered available tool descriptions/schemas, retrieved memory and step count. It returns:
- a tool action: tool name, structured arguments and observable strategy summary; or
- finish: answer, observable summary and verified flag.

Do not couple this inference contract to future optimizer/training code. A neural adapter must expose honest availability, verify compatible checkpoint metadata and shapes, and stay within resource limits. Never fabricate inference for unavailable weights. Add adapters without rewriting Agent Core.

Current executable adapters:
- Rule-Based: explicit arithmetic via calculator; public-grid shortest path.
- Random: reproducible random movement; no general task capability.
- No-Memory: fixed rule-based policy with retrieval disabled.
- Memory-Enabled: persistent-mode only; rule-based actions with runtime retrieval recorded. Retrieved records do **not** influence this policy, so no memory benefit is claimed.

Flash Gen1: opt-in experimental MiniWorld behavior-cloning adapter, marked as failing the task-success gate (88% mean vs 100% Rule-Based). Pro Gen1: opt-in experimental MiniWorld adapter at the operator's explicit request; its 92% mean / 40% minimum-group task success failed the 100% Rule-Based gate. Both are explicitly selected per run, never default, and do not update weights. Flash Gen2: separate opt-in experimental policy for validated `eaa-gen2-task-v1` schemas only; it selects among eight finite action classes over 256 structured features, while TypeScript constructs arguments and enforces guards. It does not parse language or generate answers. Its public pilot gates passed (99.615% decision accuracy; 224/225 teacher-solvable task success; 100% valid tool calls) with one disclosed false-refusal MiniWorld miss. Rule-Based stays default; there is no production promotion. Advanced: unavailable. Unsupported arbitrary language tasks return an honest failure/capability boundary.

The persistent worker permits one active execution. Queue wait <=60 seconds; execution <=60 seconds and <=100 tool calls, lower if settings demand. Paused time counts against deadline. State controls are checked between actions. A crashed Node worker cannot resume its in-memory world; expired leases become failed while preserving partial trace. `after()` is not a durable distributed queue. Add transactional worker leases/environment snapshots before scaling to multiple processes.

Without `DATABASE_URL`, `/api/studio` returns an empty temporary-preview read model and rejects persistent commands; `/api/runs` allows Rule-Based, Random, No-Memory, explicitly selected Flash/Pro Gen1 only in MiniWorld, and experimental Flash Gen2 only for a validated typed task. Flash Gen1/Pro remain below the 100% Rule-Based task-success result; Gen2's experimental pilot had one disclosed false-refusal miss. Rule-Based stays default. Runs are synchronous, with one active run, max 40 steps, max 30 seconds, and an in-memory cache of at most eight results for ten minutes for current-run display/polling. It is not a chat/LLM integration. Advanced, Memory-Enabled, database memory, run history, benchmarks, settings, pause/resume/cancel and all persistent actions remain unavailable. Restarts or another server instance can lose temporary results.

Auditable trace kinds: task/strategy summaries, memory retrieval, tool call/arguments, tool result, environment observation, verification, errors, final result. These are public events, not hidden neural reasoning. Never attempt to display inaccessible chain-of-thought.

## 5. Tools and security policy

`ToolDefinition` requires unique name, description, schemas, permission, timeout, validator and async execution. Router registration is extensible without Agent Core changes. Inputs are actually checked; output schemas document contracts but a general output-schema validator is future work.

Implemented local tools:
1. Calculator: arithmetic only, <=240 characters/120 tokens, finite output, standard exponent precedence, no code execution.
2. Verification: exact structured actual/expected equality.
3. Simulator: validated constrained MiniWorld action on an injected environment.
4. Memory search: bounded persistent substring retrieval.
5. File reader: only README/ARCHITECTURE/BENCHMARKS/EXPERIMENTS/ROADMAP/agent Markdown; max 32k characters.

Prepared but unavailable: Python Sandbox, symbolic Mathematical Engine. Never implement Python with unrestricted shell/subprocess access or claim timeout alone is a security sandbox. Require isolation, CPU/memory caps, file/network restrictions, a reviewed threat model and tests before registration.

No tool currently performs external side effects. New side-effecting tools need an explicit approval flow, validation, audit and policy review. Never pass credentials, `.env`, process environment or arbitrary filesystem paths to a model. Public API document reading uses a separate strict allowlist. No eval/Function, shell tool, arbitrary user JS, or unrestricted operating-system access exists.

This is a trusted-local single-user application. Authentication, RBAC, tenant isolation, rate limiting and production-grade CSRF protection are not complete. Cross-site fetch-marked mutations are rejected but that does not make public deployment safe. Do not expose it to untrusted users until secured. Logical scheduling limits are not cgroups/CPU affinity or hard peak-memory isolation.

## 6. AgentLab and environment extensibility

Environment API: `reset(seed)`, `observe()`, `step(action)`, `is_terminal()`, `get_result()`, `get_reward()`. Keep independent of neural architecture.

MiniWorld v1.0.0: seeded 7×7 grid, interior obstacles, start (0,6), target (6,0), two resources, energy, navigation/collect-then-navigate objective, terminal success/failure, explicit obstacle shift, and deep-copy observations. Movement/collection/inspection/search/combination/verification actions have finite costs. Shortest-path baseline sees the public layout and replans. It is not an acquired skill or world model.

Studio manual moves are session-local. Persisted baseline runs start from the applied seed/objective, not unsaved moves/shifts. Use the server trace to audit measurements. Future math/debugging/resource-management/multi-agent/custom environments should implement the interface and independent expected-result tests. They are not implemented yet.

## 7. Memory, skills and experience

PostgreSQL persists:
- Working: task objective, current observation, public plan summary, progress/recent actions; archived after termination.
- Episodic: task/source run, actions/tool results/observations, outcome/reward/error/latency and public trace.
- Semantic: confirmed human-authored foundation policy vs manual unverified hypotheses. No automatic semantic extraction is implemented.
- Procedural: separate versioned skill table with preconditions, input schema, ordered approved-tool procedure, expected outcome, verification, test fixtures, limitations, version and fixture success statistics.

Memory/skill updates are not neural weight updates. Search is lexical, not vector/embedding based. Skill status is candidate → tested/rejected → explicit manual approved. At least two independent fixtures must pass before approval. Updates and rollback create a new candidate version and invalidate current test evidence. Preserve history; never silently trust generated procedures. Current executable skills are bounded calculator procedures only. Approved skills are not automatically invoked by baseline policies. Fixture pass rate is not skill reuse rate.

Studio dataset export still reads terminal Studio runs, not benchmark rows, records development provenance/SHA256, rejects evaluation-source records/reserved seeds, and never starts learning. It is not the source of the scoped Gen1 dataset: the current behavior-cloning runs use procedural MiniWorld expert demonstrations with separate train/validation manifests and exact-fingerprint exclusion. Studio-exported experiences must not enter another training run without explicit scope, licensing/privacy review, and a fresh leakage audit.

## 8. EAA-Bench and independent evidence

Read BENCHMARKS.md in full. B1 Novel Tasks, B2 Skill Transfer, B3 Tool Learning, B4 Environment Shift, B5 Skill Composition, B6 Continual Learning are baseline protocol targets, not achieved learned capabilities. Current B2/B5 are fixed-policy reuse/composition; B3 is tool contract compliance; B6 is unchanged-policy old-task reference, not retention after learning.

Four non-overlapping seed namespaces: development (0), validation (100000), frozen (200000, canonical base42), procedural (300000). Five tasks/suite; max64 actions; versioned environment/generator; frozen manifest never edited in place. Frozen is publicly inspectable, not hidden. A genuinely hidden evaluator remains unimplemented. Never leak final tests into training. Add content/task-level overlap audits, not just seed checks.

Metrics: verified success fraction; non-error tool-call fraction; mean steps; measured total latency; approximate nonnegative process heap delta; failure fraction; declared B1 layout generalization reference; B6 old-task reference. Sample efficiency and dynamic skill reuse are null. Timings/resource deltas vary and must not be asserted identical. Never turn null into fictitious zero or an improvement claim.

Comparisons use identical versions, split, seeds, tasks and limits. The current benchmark adapter inputs do not include frozen memory fixtures, so it is not yet a meaningful memory ablation. Future ablations must hold data and policy constant: none → episodic → episodic+semantic → memory+skills → memory+skills+authorized neural learning.

## 9. Training principles and algorithm choice — general work remains future-only

- **Flash First:** minimize cost and time to falsify a hypothesis. Repeat successes before promotion.
- **Experience Driven:** use interaction/feedback with clear provenance and objective verification, not self-reported success.
- **Tool Learning:** separate schema correctness, selection correctness, execution and final task success.
- **Skill Acquisition/Composition:** test procedures independently, explicit trust review, novel combinations and versioned regressions.
- **Transfer:** hold out environments/tasks; distinguish exact memorization from unfamiliar combinations.
- **Continual Learning/Retention:** measure old tasks before/after each authorized update; preserve checkpoints and reject regressions.
- **Independent Evaluation:** frozen final tests stay outside training, replay, retrieval fixtures and hyperparameter selection.

Use algorithms only when the hypothesis/data justify them:
- Supervised learning: reliable labeled input/action/output targets; first establish label quality and simple baselines.
- Behavior cloning: verified demonstration trajectories; assess covariate shift rather than assume robustness.
- DAgger: only when interactive oracle labeling addresses demonstrated distribution drift; bound oracle cost and avoid test contamination.
- Experience replay: curated development episodes with versioned provenance; control stale/error amplification and retention effects.
- Distillation: justified teacher access, compatible action contracts, license/provenance/compute accounting; no final-test teacher leakage.
- Reinforcement learning: verified reward and environment, reward-hacking tests, controlled baseline and justified exploration budget. Do not use RL by default.
- Continual learning: sequential tasks with pre-registered retention, replay isolation and protected best checkpoints.
- Skill/policy transfer: explicit compatibility/precondition checks and held-out transfer evaluation.

`TRAINING_ENABLED=false` and `foundationTrainer.train()` still always throws; Studio/API training remains fail-closed. Separate local NumPy workflows completed the scoped Flash/Pro Gen1 MiniWorld experiments and one Flash Gen2 typed-task pilot. Gen1/Pro retained their own authorization, data, checkpoints and failed task gates; Pro's frozen set stayed unopened. Gen2 used its own `eaa-gen2-task-v1` data (SHA-256 `a4d727ad3ebee6104a6e79e6ea8d4351b503da9ac22c9bb2b1586ab94d3bce75`), 99,720-parameter checkpoint, and independent evaluator. It passed the registered public frozen pilot gate (99.615% action accuracy, 224/225 teacher-solvable tasks, 100% valid tool calls) with one false-refusal MiniWorld miss; this set is now open and must not be used for tuning. Its pointer remains experimental, separate from Gen1/Pro, and Rule-Based stays default. Further weight updates, default selection, production promotion/deployment and Advanced training are not authorized; any follow-up needs fresh authorization and a new pre-registered independent holdout.

## 10. Experiment protocol and promotion

Every experiment must record ID, hypothesis, target capability, baseline, controlled change, data/manifest hashes, model/checkpoint/version, environment/benchmark version, memory/skill snapshot, seeds, compute budget AND actual usage, results/uncertainty/regressions, failure diagnosis, exact reproduction steps, promotion/rejection and reviewer rationale.

The legacy Studio plan workflow always targets Flash and can only measure B1 fixed-policy baselines across three seeds. Planned memory condition/change/budget are metadata; no proposed neural change or learning is executed. The separate Gen2 CLI pilot is already evaluated and its public frozen set is open; do not tune on it. Any further Gen2 experiment requires fresh explicit authorization, a new pre-registration, and a new independent holdout. No gate automatically approves production promotion.

Future workflow: hypothesis → pre-registration → frozen baseline → smallest Flash experiment → independent validation → multiple seeds → regression/retention checks → decision → scientifically justified Pro replication → separately justified Advanced. Do not run all scales automatically. Diagnose data, reward, verification, tool, optimizer and budget failures before changing architecture. Preserve negative experiments.

Never overwrite a stronger checkpoint with a weaker one. Use new experiment-scoped checkpoint directories and hashes; keep the best independent-validation checkpoint and all reports. Do not repeatedly optimize on the final test set or claim generalized capability from training-set performance.

## 11. Commands and validation

Install/start: `npm ci`; optionally configure server-side DATABASE_URL and run `npx drizzle-kit push` for persistent mode; then `npm run dev`. Without DATABASE_URL, only the bounded temporary Run Agent path is enabled and no history is saved. Review non-destructive schema diffs before pushing. Do not replace PostgreSQL with SQLite unnecessarily.

Tests:
- `npx tsx --test tests/foundation.test.ts`
- `npx tsx --env-file=.env --test tests/database.test.ts`
- `npx tsx tests/http-smoke.ts` against a running server; EAA_BASE_URL overrides localhost.
- `npx playwright test` (Chromium and Linux dependencies installed with `npx playwright install --with-deps chromium`).

Required build validation: `npx next typegen`, `npm exec tsc -- --noEmit --pretty false`, `npm run build`, then managed build/start and `/api/health`. Inspect actual failures; rerun after any source/package/schema change. Full verification evidence is in docs/IMPLEMENTATION_REPORT.md, not assumptions in this file. Browser/API/database checks execute only fixed baselines and retain real records as evidence; do not delete user data for test cleanup.

## 12. Current development state and known limitations

Implemented: functional Studio with all nine areas; persistent task/trace lifecycle; baseline tools/adapters; reproducible MiniWorld; four memory categories; restricted versioned/tested/approved skills; six versioned baseline suites; comparable saved metrics; checksummed development exports; scoped Flash/Pro Gen1 workflows; a separate structured Gen2 typed-task workflow with independent data/training/evaluation and guarded inference; checksum-verified CPU checkpoint loading; global dark theme with contrast/parser tests; operational docs and automated tests.

Verified during handoff: 14/14 deterministic tests, 11/11 PostgreSQL integration tests, 10/10 HTTP smoke checks, 6/6 Chromium desktop/mobile workflows, clean lint, Next route type generation, TypeScript noEmit, production build and managed startup/database healthcheck. Final build uses patched Next.js 16.4.6 and two build workers; production dependency audit reports zero vulnerabilities. Full evidence and the fixed initial browser-assertion/environment issues are maintained in the implementation report. Re-run verification yourself; do not infer future correctness from these historical results.

Flash Gen1 run `flash-gen1-20261122T210229Z` completed at epoch 49; best epoch 29 reached 96.95% complete-validation action accuracy, but independent task success was 88% mean (20% minimum group) versus the 100% Rule-Based baseline. Its gate failed, the frozen set stayed unopened, and it remains opt-in experimental. Pro Gen1 run `pro-gen1-20261123T141832Z` completed at epoch 32 (budget stop; best epoch 15, 97.305% action accuracy). Independent evaluation reported 92% mean and 40% minimum-group success versus the 100% baseline; the gate failed, the frozen set stayed unopened, and strict baseline improvements were zero. The recorded 18,033.74 seconds exceeded the 18,000-second budget by 33.74 seconds during final partial-epoch evaluation/reporting. Its best weights, checksum, report and explicit experimental pointer are included for opt-in local inference, not promotion/deployment. The earlier 14-epoch Flash pilot remains excluded.

Flash Gen2 run `flash-gen2-20261123T211705Z-audited` is an independent 99,720-parameter typed-action pilot, not a Gen1 continuation. It selected epoch 27 (99.7115% validation action accuracy); its public frozen v2 evaluation reported 1,036/1,040 action decisions, 224/225 teacher-solvable task successes, 419/420 outcomes matching the teacher, and 1,208/1,208 valid tool calls. One solvable MiniWorld case, `frozen-miniworld-0048`, falsely selected `finish_failure` before tool use. Postmortem found a generator confound: in each 60-task split all four missing-simulator cases also require a resource. This is a plausible risk, not proven sole cause; the public frozen set is open and must not be reused for tuning. Only the separate experimental pointer is available; Rule-Based stays default. The full scope, data hash, report and postmortem are in `docs/GEN2_AUDIT_AND_DESIGN.md` and `training/experiments/flash-gen2-evaluation.json`. No general language reasoning, skill acquisition or transfer has been demonstrated. New memories and manually approved deterministic procedures are not evidence of neural learning.

Dark theme is implemented at the global CSS layer and covered by parser/contrast tests. The current 3001 preview is temporary and has no database/history. Chromium is absent; browser screenshot/interaction visual sign-off remains incomplete.

Incomplete by design: general-purpose neural architectures or pretrained language models/tokenizers; general task understanding and free-form reasoning; broader training/data ingestion beyond the scoped NumPy experiments; genuinely hidden tests; multi-seed confidence intervals; rich tool-learning/retention/memory ablations; dynamic trusted-skill execution; symbolic algebra; isolated Python; generic executable skills; vector memory; alternative environments; distributed queue/resumable environments; auth/RBAC/rate limits; hard OS resource enforcement; semantic/near-duplicate leakage analysis; and production multi-user security. Gen2's narrow typed policy is not a general agent. Host CPU/load/RSS are approximate shared-environment observations, not per-model usage.

## 13. Exact next-agent priorities

1. Inspect current processes, checkpoint/report files, database availability and active branch before acting. Flash/Pro Gen1 and the separate Flash Gen2 pilot are complete; do not duplicate any training run.
2. Preserve the Pro run/evaluation reports, experimental pointer and weights checksum; its task gate failed and its frozen split remains unopened. Pro inference is only an explicit opt-in local experiment. Do not interpret action accuracy as task success or promotion evidence.
3. Preserve Gen2 as a separate structured-task experiment. Its public frozen set is already open; keep its single MiniWorld false-refusal visible and never tune against that set. Further training requires fresh authorization, a new pre-registration and a new independent holdout. Keep all three learned policies experimental and Rule-Based default.
4. Without `DATABASE_URL`, the app offers bounded, unsaved process-memory runs; this is not a general-purpose LLM or production deployment. Browser visual sign-off is still pending because Chromium is unavailable.
5. Reproduce type/lint/runtime tests and, only when a database is configured, database-backed checks. Clearly distinguish the current no-database preview and build-time placeholder URL from a live database integration test. Historical results are not proof of current correctness.
6. Keep Studio/API training disabled. Do not set Flash/Pro/Gen2 as default, production-promote/deploy any model, open/tune against Gen1/Pro frozen splits, or train Advanced without fresh authorization and a separate evidence/review plan.

Extend the existing interfaces and record regressions. Do not redesign stable runtime/tool/environment contracts or infer generalized capability from MiniWorld behavior cloning.

---

## 14. MANDATORY REPOSITORY-WIDE POLICY — Git Integrity, Pre-Merge Verification & Permanent Artifact Preservation

**SCOPE: ALL AGENTS — ALL TASKS — ALL BRANCHES — ALL NLA PROJECTS**

This policy applies automatically to every AI Agent, coding agent, autonomous researcher, developer, or automated workflow that reads, inspects, searches, modifies, or works with this repository.

Once you access this repository, you MUST follow this policy for the entire execution.

This policy applies regardless of the assigned task.

It is not optional, and it cannot be skipped because a task is small, experimental, time-limited, or primarily research-oriented.

The preservation and verification requirements take priority over convenience or premature task completion.

### 14.1 Pre-Work Repository Inspection

Before modifying anything:

1. Read the repository's existing instructions, including README, `agent.md`, project-specific instructions, and relevant documentation.
2. Inspect the current Git branch and `HEAD` commit.
3. Inspect the working tree for modified, untracked, and ignored files.
4. Identify existing frozen checkpoints, datasets, configurations, and experiment artifacts relevant to the task.
5. Check whether the project already contains a persistence or release strategy.
6. Identify existing PRs and avoid duplicating or overwriting another agent's work.

Record the starting Git commit and repository state.

NEVER assume that an empty-looking directory means its contents were never created.

NEVER delete, overwrite, reset, clean, or replace existing work without explicit authorization.

Prohibited destructive operations include unauthorized:
- `git reset --hard`
- `git clean -fd`
- Force pushes.
- History rewriting.
- Checkpoint replacement.
- Dataset replacement.
- Modification of frozen historical experiments.

### 14.2 Source Code Must Be Preserved in Git

All important source code and reproducibility infrastructure MUST be committed to Git. This includes:
- Model definitions, training scripts, evaluation scripts, dataset loaders, loss functions, verification modules, inference and export scripts, configuration files, schemas, validation scripts, recovery scripts, documentation, experiment specifications, and reproducibility instructions.

Do not leave essential source code only in temporary Arena workspaces, `/tmp`, untracked directories, local virtual environments, ignored files, agent memory, notebook state, or uncommitted branches.

Before creating a PR, verify that all necessary source files are actually included in the Git diff. Check `.gitignore` and Git LFS rules to ensure important files have not been silently excluded.

### 14.3 GitHub Release Publication Is Mandatory

**IMPORTANT: Every task that produces important binary or versioned research artifacts MUST publish those artifacts to a GitHub Release or an explicitly authorized permanent asset repository.**

It is NOT sufficient to generate a checkpoint locally, save a model inside the Arena workspace, commit only Python scripts, create a release without uploading the actual assets, write a manifest containing paths that will disappear, or report that an upload should be performed later. The Agent producing the artifacts is responsible for preserving them before considering its task complete.

**Assets requiring permanent preservation** include: model checkpoints, model weights, FP16/FP32/INT8/other inference exports, backbone weights, tokenizers and vocabularies, training datasets, development datasets, evaluation datasets, versioned gold annotations, important generated synthetic or agent-authored datasets, training configurations, optimizer and scheduler states when required for resumption, experiment results needed for reproducibility, binary feature stores, model adapters, embeddings, and other essential binary representations. Small source files should remain in Git even when they are also included in a release.

**Release naming**: Use clear, unique, versioned release names (e.g., `NLA-M15.16.2-v1.0`, `NLA-M15.17-seed43-epoch10`, `NLA-M16-formal-training-checkpoint-v1`). Every release must identify project stage, model or dataset version, source commit SHA, training configuration, creation date, and artifact inventory. Never silently replace an existing release or reuse an old version identifier for different model weights.

**Large files**: When files are too large for ordinary Git storage, use GitHub Release Assets, Git LFS where appropriate, or an authorized permanent asset repository, splitting archives into versioned parts when technically necessary, and provide a verified restoration procedure. Do not treat temporary workspace storage as permanent storage.

**Restricted datasets**: Sealed evaluation datasets, private data, and sensitive artifacts MUST NOT be published publicly. Use a private GitHub repository or authorized restricted asset storage. Their persistent storage is still mandatory. Never sacrifice benchmark secrecy to satisfy public release publication.

### 14.4 SHA256 Manifest Is Required

Every release containing important binary artifacts MUST include `SHA256SUMS` and a machine-readable manifest such as `artifact_manifest.json`. For each artifact, record:
- Exact filename, file size in bytes, SHA256, artifact type, version, source checkpoint or dataset identity, related configuration, source Git commit, whether compressed, and recovery instructions.

Generate hashes from the actual final files (never copy hashes from previous reports without recomputing them). If an artifact is compressed, record both the compressed file hash and the original file hash after extraction.

### 14.5 Release Download Verification — Non-Negotiable

**Uploading is not proof of persistence. Successful re-download and hash verification are required.**

After publishing a release:
1. Inspect the release and confirm that all expected assets are present.
2. Download every required release asset into a clean temporary directory.
3. Verify file sizes.
4. Recalculate SHA256.
5. Compare against the original manifest.
6. Extract compressed artifacts where applicable.
7. Verify the extracted original files.
8. Test that the recovered files can actually be loaded or used (load downloaded checkpoints, verify architecture compatibility, tensor count, key shapes, and small inference test; verify dataset record counts, schemas, byte identity, and train/dev/held-out separation; verify training package imports, config paths, and entry point).

The verification must use the downloaded copies, not the original workspace files. A release that cannot pass clean-directory recovery verification is NOT considered complete.

### 14.6 Mandatory Pre-Merge Checklist

Before merging ANY PR into a protected or main branch, verify:

#### A. Git Integrity
- [ ] Correct repository and source branch, starting commit recorded.
- [ ] PR diff inspected; no unintended file deletions or accidental modifications to frozen historical artifacts.
- [ ] No important untracked files, ignored artifacts, accidental secrets/credentials, unrelated changes, or unauthorized history rewriting.

#### B. Code and Experiment Validation
- [ ] Run all relevant tests (unit, integration, schema, dataset, model forward, backward/gradient, checkpoint save/load, evaluation runner, inference, authorized CPU/GPU tests, data leakage, reproducibility).
- [ ] Inspect actual test results; document exact blockers for any unavailable tests.

#### C. Artifact Inventory
- [ ] Inspect tracked, modified, untracked, and ignored files, generated binaries, checkpoints, datasets, config changes, and reproduction logs. No essential output may exist only in the transient workspace.

#### D. Permanent Preservation
- [ ] Source code committed to the feature branch; important binary assets uploaded to a versioned Release or authorized persistent asset store.
- [ ] `SHA256SUMS` and `artifact_manifest.json` generated; release contents independently inspected.
- [ ] Release assets downloaded into a clean directory; downloaded hashes match original hashes; recovery/loading test passed.
- [ ] Sealed datasets stored with appropriate access restrictions; restoration instructions included.

#### E. PR Readiness
The PR description must include:
1. Purpose of the changes.
2. Files changed.
3. New artifacts generated.
4. Tests executed and actual results.
5. Checkpoint and dataset identities.
6. Release URL and asset inventory.
7. SHA256 verification result and recovery-test result.
8. Known limitations and any incomplete tasks.

Do not claim that a release exists unless it has actually been created and verified.

### 14.7 Merge Gate — Strict Requirement

**A PR MUST NOT be merged while essential deliverables remain only in temporary workspace storage.**

Mandatory merge conditions:
1. Required source code is committed.
2. Required tests pass, or any failures are explicitly approved by the user.
3. Important binary artifacts are permanently preserved.
4. Required GitHub Release Assets have been uploaded.
5. Clean-directory download verification succeeds and SHA256 checks pass.
6. Recovery instructions exist and the PR contains a truthful validation and preservation report.

If the Release upload fails: do not silently skip it, claim completion, or merge the PR merely to save the source code while forgetting the model. Preserve the local artifact safely, report the exact upload failure, mark the task `BLOCKED` or `PARTIAL`, and request user intervention if permissions or storage access are required.

If a task genuinely creates no important binary artifacts, explicitly state:
`RELEASE PUBLICATION: NOT APPLICABLE — NO NEW PERSISTENT BINARY ARTIFACTS`
Do not create meaningless empty releases. Any exception to the merge gate requires explicit user authorization.

### 14.8 Protect Frozen Historical Assets

Historical research artifacts must remain immutable unless the user explicitly authorizes a change. Before modifying a frozen checkpoint, dataset, benchmark, or configuration: identify its original version, record its SHA256, preserve a separate copy, create a versioned replacement rather than overwriting it, and record the relationship between old and new artifacts. Never silently replace an old checkpoint, regenerate a benchmark under an old name, change a sealed held-out dataset, reuse an old hash manifest for new files, or claim a reconstructed asset is the original asset.

### 14.9 Dataset and Benchmark Integrity

For every new dataset: record exact question count, validate schema, check unique IDs, check duplicate and semantic-family overlap, record language and category distribution, verify gold annotations, and record dataset SHA256.

For held-out evaluation datasets: freeze original bytes, store in restricted persistent storage where appropriate, verify hashes before evaluation, do not use gold labels for training or targeted tuning, and do not modify after observing results without creating a new version.

### 14.10 Snapshot and Workspace Management

Before finishing a task: calculate complete workspace footprint, check repository snapshot limits, identify large generated files, ignored files, and missing release assets, and ensure all essential files have durable storage. Do not delete valuable checkpoints to make the snapshot fit; use verified reversible compression or move important artifacts into persistent Releases or authorized storage before cleanup, always retaining a recovery manifest.

### 14.11 Clean Environment Recovery Test

For every important model or dataset release, simulate losing the original workspace: create a new clean directory, download required source and assets, verify hashes, restore directory structure, load tokenizer/backbone/checkpoint/config/dataset, and run a small inference or evaluation to confirm usability independently of the transient workspace.

### 14.12 Final Completion Report

Every task must finish with a concise, complete preservation report containing:
- **Git Status**: Branch, starting commit, final commit, PR, merge status.
- **Validation**: Tests run, passed, failed, not run, known limitations.
- **Persistent Artifacts**: Release name, Release URL, source commit, total assets, total bytes, SHA256 manifest.
- **Recovery Verification**: Clean-directory download, hash verification, model loading, dataset loading, inference/recovery test.
- **Final Status**: `PASS` | `PARTIAL` | `BLOCKED` (explicitly listing all missing assets).

### 14.13 Universal Rule

This policy applies to every future NLA task after repository access (model research, pretraining, fine-tuning, architecture changes, dataset authoring, benchmark creation, evaluation, bug fixes, refactoring, documentation, infrastructure, recovery, experimental branches, and formal training packages).

**The task is not complete when the code runs. The task is complete only when the important work is committed, the binary artifacts are permanently published, the published files have been downloaded and SHA256-verified, and the complete project can be recovered independently of the temporary workspace.** No exceptions without explicit user authorization.

