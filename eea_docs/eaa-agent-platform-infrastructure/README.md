# EAA Studio

**Experience-Adaptive Agent · EAA Engine · Foundation Phase**

A local interactive research platform for inspecting agent execution, collecting experience, and establishing reproducible baselines. Flash Gen1 MiniWorld task success was 88% versus 100% for the Rule-Based baseline, so it is opt-in experimental only. Pro Gen1 achieved 97.31% full-validation action accuracy but only 92% mean task success (40% minimum group) versus the same 100% baseline; its task gate failed and the frozen set stayed closed. Following the explicit operator request, Pro remains an opt-in experimental MiniWorld adapter. The separate Flash Gen2 typed-policy pilot passed its registered public frozen-set gate (99.615% decision accuracy; 99.556% success among teacher-solvable tasks; 100% valid tool calls) and is also opt-in experimental only. It selected one premature stop in a solvable MiniWorld case and does not understand free-form requests or establish general agent capability. Rule-Based remains default; no neural policy is production-promoted, and no production deployment has occurred. Studio/API training remains disabled. These small research models are not intelligence claims.

## Run locally

Requirements: Node.js 22+ and npm. PostgreSQL is optional for temporary preview and required for persistent runs, history, memory, benchmarks, settings, and research records. Approximately 4 GB host RAM is recommended for full local use. Target compute budget: two CPU cores, one active agent execution, no GPU or paid service required.

1. `npm ci`
2. Optional: configure `DATABASE_URL` in `.env` for PostgreSQL-backed persistence. Never commit production credentials. Without it, the app offers bounded in-memory Run Agent execution with no saved history.
3. With a database configured, run `npx drizzle-kit push` to create the `eaa_*` tables; review changes before applying to a nonempty external database.
4. `npm run dev` — open http://localhost:3000.
5. `/api/health` verifies database connectivity when configured. Persistent-mode first load inserts default settings, one human-authored semantic policy record, and one **untrusted candidate** arithmetic skill; it does not manufacture execution or benchmark results.

For production, use `npm run build` then deploy through a trusted process manager. The platform sandbox uses its managed build/start tool. Do not expose this single-user workspace directly to the public internet; authentication and multi-tenant isolation are not implemented.

## What works

- Dashboard with real database totals, actual baseline measurements, model status, recent executions, research activity, and host/process resource snapshots.
- Problem Solver with categories, task/constraints/structured JSON, four explicitly non-neural baselines, the opt-in `Structured Gen2 prototype`, opt-in Flash Gen2 typed-policy inference, opt-in Flash/Pro Gen1 MiniWorld adapters, model-availability gating, tool permissions, limits, run lifecycle, auditable traces, and JSON exports. With PostgreSQL, runs are persisted and controllable; without it, supported runs execute temporarily in process memory and are not saved or listed as history.
- AgentLab with deterministic 7×7 MiniWorld, obstacles/resources, seeded variation, environment shift, manual controls and independent verification. Server runs use the same persistent or temporary mode as Problem Solver.
- Calculator (bounded parser, no eval), verifier, MiniWorld simulator, memory search and strictly allowlisted documentation reading. Python and symbolic algebra are unavailable.
- Working, episodic and semantic records plus versioned procedural skills. Skills require independent test fixtures and explicit approval; edits/rollback invalidate trust.
- Six EAA-Bench baseline protocols with disjoint development/validation/frozen/procedural namespaces, reproducible task outcomes and recorded metrics. No claims of actual neural learning or hidden-test secrecy.
- Scoped Flash/Pro Gen1 MiniWorld behavior-cloning experiments and an independent Flash Gen2 typed-task/tool-policy pilot, each with separate data, checkpoints, identities, and evaluation. Gen1 stays opt-in MiniWorld-only; Pro's task gate failed (92% mean, 40% minimum group vs 100% Rule-Based). Gen2 passed its small public frozen-set pilot, but remains opt-in experimental, has a disclosed MiniWorld failure, and is not a natural-language model. Rule-Based remains default; no policy is production-promoted. Gen1/Pro history and checkpoints are not reused by Gen2. Studio/API training remains locked. No general-purpose chat/LLM provider is integrated.
- Search (Ctrl/Cmd+K), documentation reader, responsive navigation, settings and local execution safeguards.

## Simple solver and developer metrics

Visitor and Developer modes share the streamlined Problem Solver. Its model selector retains the first three existing options: M15.4, M15.3 and M14 Micro-CoT; other historical model artifacts are not deleted. Models with missing checkpoints are marked unavailable and the first installed option is selected. Checkpoint presence does not guarantee that the Python runtime and dependencies are installed. The separately preserved CPU-adapted 20M Language Student is not yet wired into this solver.

Developer mode adds per-run generated-token counts, tokens/second and context usage when reported by the adapter. Tokens/second divides generated tokens by reported model elapsed time, which includes model loading and tools but excludes process startup; context refers to the active turn's encoder input and limit, not a persistent chat-history total. Unsupported or unreported measurements appear as a dash. Advanced controls and the older research tools remain accessible in Developer mode.

## Try it

1. Open **Problem Solver**, choose the arithmetic example, and run the Rule-Based Agent. `(24 * 7) + 18` returns **186** from the real calculator.
2. Open **AgentLab**, choose a seed and objective, and run the baseline. Inspect its tool calls and terminal verification in the solver.
3. To try Pro, choose **Simulation tasks**, select **Pro** as the adapter, and run a MiniWorld objective. It is experimental, may fail even on simple tasks, and does not update weights; Rule-Based remains the default. Without PostgreSQL, the run is temporary and not saved.
4. To try Flash Gen2, click **Gen2 doc check**, keep its explicit typed-task JSON, select **Flash Gen2** in the adapter list, and run. It is an opt-in experimental structured policy, not a free-form language agent; inspect the decision, tool and verification trace, including its disclosed MiniWorld limitation.
5. With PostgreSQL configured, open **Benchmarks** and run all six suites for rule-based and random agents. Compare identical seeds under validation conditions.
6. With PostgreSQL configured, open **Skills**. Test the candidate arithmetic procedure, inspect fixtures, and explicitly approve it. New versions require new testing.
7. With PostgreSQL configured, open **Experiments**, write a hypothesis, and measure the baseline. This cannot launch a Flash model or training job.

The deterministic baselines and structured Gen2 policy cannot solve arbitrary language/reasoning problems. Gen2 requires an explicit validated task schema; it does not parse free-form intent. Unsupported tasks fail honestly. Persistent-mode records remain inspectable, while temporary-mode results expire and are not saved. Natural-language constraints are recorded, not semantically interpreted or guaranteed by the fixed policy. Benchmarks, memory, settings, experiments, and other persistent actions require PostgreSQL.

## Tests and validation

- `npx tsx --test tests/foundation.test.ts tests/local-preview-runs.test.ts` — runtime/security/environment/evaluation/training-lock and temporary-run tests.
- `npx tsx --env-file=.env --test tests/database.test.ts` — PostgreSQL integration; preserves all records and labels measured runs.
- `npx tsx tests/http-smoke.ts` — running-server lifecycle/API tests. Set `EAA_BASE_URL` if not http://localhost:3000.
- `npx playwright test` — browser smoke tests (install Chromium and Linux libraries once with `npx playwright install --with-deps chromium`; on an already provisioned host, `npx playwright install chromium` is sufficient).
- `npx next typegen`
- `npm exec tsc -- --noEmit --pretty false`
- `npm run build`

Tests execute deterministic policies only. They do **not** train a model. Integration tests retain genuine measurements as foundation verification evidence; no synthetic success records are inserted.

## Source map

`src/components/eaa/` Studio UI · `src/lib/eaa/` contracts/runtime/adapters/tools/environments/memory/evaluation/datasets/training lock · `src/db/` Drizzle client/schema · `src/app/api/` endpoints · `tests/` checks · `benchmarks/manifests/` versioned frozen audit set · `training/` scoped, local MiniWorld research experiments; Studio/API training remains locked.

## Read next

- [agent.md](agent.md) — canonical, comprehensive operational manual for the next coding/training agent.
- [ARCHITECTURE.md](ARCHITECTURE.md) — implementation boundaries and limitations.
- [BENCHMARKS.md](BENCHMARKS.md) — measured metrics and scientific limitations.
- [EXPERIMENTS.md](EXPERIMENTS.md) — Flash-first protocol and promotion requirements.
- [ROADMAP.md](ROADMAP.md) — next phases and exact priorities.
- [docs/ASSESSMENT.md](docs/ASSESSMENT.md) — original repository inspection.
- [docs/IMPLEMENTATION_REPORT.md](docs/IMPLEMENTATION_REPORT.md) — verification evidence and incomplete features.
