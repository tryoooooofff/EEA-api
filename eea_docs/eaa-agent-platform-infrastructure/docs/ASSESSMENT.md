# M0 — repository assessment and implementation plan

## Inspected state
The original repository is a minimal Next.js 16.4 App Router starter using React 19.2, TypeScript 5.9, Tailwind 4, PostgreSQL, and Drizzle ORM 0.45. The initial page only performs a database health query. The database client and `/api/health` are preserved. The schema is initially empty. No neural implementations, model weights, datasets, simulation environments, tests, or project instruction documents were found. Existing scripts: dev, build, start, lint, typecheck. The inspected runtime is Node 22; the host reports four logical CPUs and approximately 3.9 GB memory, but implementation targets the requested two-core CPU budget.

## Decisions
- Preserve Next.js, PostgreSQL, Drizzle and Tailwind; no Python runtime or external AI service is required.
- Use typed TypeScript interfaces to separate inference, runtime, tools, environments, evaluation, and inactive training infrastructure.
- Use a single-process bounded asynchronous execution manager and durable PostgreSQL execution records. This is not a distributed worker system.
- Make all neural model slots unavailable. Only named non-neural baselines may execute.
- Persist tasks, traces, four memory categories, versioned skills, benchmark measurements, experiment plans and settings.
- Implement deterministic local arithmetic, verification, allowlisted documentation reading, memory search and MiniWorld. Explicitly disable Python and symbolic algebra until a reviewed isolated implementation exists.
- Keep training blocked unconditionally during foundation.

## Milestones
M1 contracts/schema → M2 Studio dashboard/solver → M3 adapters/tools/execution → M4 MiniWorld → M5 memories/skills → M6 independent benchmarks → M7 experiment planning/training contracts → M8 tests, documentation and handoff.

## Verification strategy
Pure tests cover arithmetic parsing, permission boundaries, MiniWorld reproducibility, environment termination, adapters, benchmark splits and training lock. PostgreSQL integration checks cover durable runs, lifecycle controls, memory, skill approval, settings and experiments. Finish with Next type generation, TypeScript noEmit, production build and platform startup/healthcheck. Document actual output rather than inferred capability.
