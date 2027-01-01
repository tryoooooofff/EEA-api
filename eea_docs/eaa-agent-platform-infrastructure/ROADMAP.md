# EAA roadmap

## Foundation — implemented; scoped local experiments complete

Flash Gen1 MiniWorld task success was 88% versus the 100% Rule-Based baseline; it remains opt-in experimental and not default. The Pro Gen1 run achieved 97.31% action accuracy but 92% mean / 40% minimum-group task success versus the same baseline; its task gate failed and the frozen set remained unopened. At the explicit operator's request, Pro's epoch-15 checkpoint is bundled behind an opt-in experimental MiniWorld pointer. A separate Flash Gen2 typed-task pilot passed its pre-registered public frozen-set gate (99.615% decision accuracy, 99.556% task success on teacher-solvable cases, 100% valid tool calls) and is available only via its separate experimental pointer; one solvable MiniWorld case failed. Rule-Based remains default; no production promotion/deployment or additional training is authorized. Studio/API training remains locked. See `training/experiments/` and `training/README.md`.

- **M0:** Repository/resources inspected; starter stack preserved. See `docs/ASSESSMENT.md`.
- **M1:** Typed contracts and persistent PostgreSQL schema.
- **M2:** EAA Studio dashboard, solver, trace visualization, model status, search and documentation.
- **M3:** Four non-neural adapters, permission-checked local tools, single-worker scheduling, limits, lifecycle controls and traces.
- **M4:** Seeded MiniWorld, resources/obstacles/energy, objectives, shifts, manual/server execution and verification.
- **M5:** Four memory categories, durable episodes, searchable knowledge, candidate/test/approve skills with versioning and rollback.
- **M6:** Six baseline evaluation protocols, four disjoint seed namespaces, public frozen manifest, saved measurements and equivalent-condition comparisons.
- **M7:** Checksummed Flash/Pro Gen1 behavior-cloning runs, full validation, independent task evaluation and experiment-scoped checkpoints. Studio/API training remains fail-closed.
- **M8:** Operational manual, architecture/research documentation and automated validation. See `docs/IMPLEMENTATION_REPORT.md`.
- **M9:** Separate `eaa-gen2-task-v1` typed policy prototype, auditable feedback traces, de-duplicated disjoint datasets, bounded CPU training and independent frozen evaluation. The pilot gates passed; Flash Gen2 remains experimental-only with one disclosed MiniWorld failure.

Foundation, the MiniWorld behavior-cloning experiments, and the narrow typed-task Gen2 pilot do not establish a generally capable agent, free-form language understanding, learned reasoning, skill transfer, or production multi-tenancy.

## Next phase — before broader training or release
1. Reinspect current files, database, model artifacts, resources, and live jobs. Read `agent.md` fully.
2. Reproduce tests/build/health checks and retain negative results.
3. Preserve and review the completed Pro evaluation against Flash and the 100% Rule-Based baseline. The opt-in Pro inference does not change its failed task gate; do not repeat training or promote it.
4. Preserve the Gen2 pilot report and its one failed MiniWorld case. The public frozen set is already opened; do not use it to tune another checkpoint. Further training needs fresh authorization and a newly frozen independent holdout.
5. Add multiple-seed replications, task-level regression analysis, uncertainty intervals, and more challenging environments before making scaling claims.
6. Add stronger task/content-level overlap audits, immutable data/memory/skill manifests and genuinely hidden holdouts.
7. Add authentication/rate limits before any shared or internet deployment; add a durable queue before multi-process execution.

## Promotion gates
- Flash remains experimental until repeated independent results meet pre-registered task-success criteria and a separate review accepts the regressions/limitations.
- The one-off Pro run failed its task-success gate (92% mean, 40% minimum group vs 100% Rule-Based). Its best checkpoint is now exposed only as an opt-in experimental MiniWorld policy at the operator's explicit request; it is not default or production-promoted. Further training and production deployment/promotion require separate authorization and review.
- Flash Gen2 passed only its pre-registered synthetic typed-task pilot gates. Its checkpoint is opt-in experimental; it is not a natural-language agent, Rule-Based stays default, and production promotion requires broader independent tasks, multiple seeds, regression analysis and separate review.
- Advanced (100M target) requires demonstrated Pro limitations that scale plausibly addresses, independent evaluation, and separate resource authorization.
- Never automatically run all scales. Never equate parameter count with demonstrated intelligence.

## Deferred engineering
General neural architectures/tokenizers; free-form natural-language reasoning; learned skill acquisition/transfer; DAgger/RL/continual learning; isolated Python and symbolic algebra; generic executable skills; genuine hidden remote evaluation; semantic/near-duplicate data analysis; vector retrieval; multi-agent/debugging/resource-management environments; hard OS resource isolation; distributed/resumable workers; authentication/RBAC/multi-tenant security. Gen2's structured evidence checks and fixed workflows do not imply general research or coding skills. These remain unimplemented unless separately justified and authorized.
