# Flash Gen2.1 natural-language core pilot — evaluation notes

Experiment: `eaa-flash-gen2.1-natural-language-core-pilot-03`
Model: `flash-gen2.1-intent` (`flash-gen2.1-natural-language-router-pilot-01`)

## Scope and limits

A bounded English/Chinese router for explicit arithmetic and evidence lookup over the existing project-document allowlist. It emits validated `eaa-gen2-task-v1` proposals, asks for clarification when needed, and produces no-tool proposals for unsupported requests. This synthetic, template-based pilot is not open-domain language understanding, does not generate free-form answers, and never executes its proposals.

## Data and training

- Independent development, validation, and public frozen splits: 512 examples each (128 per intent and 256 per language in each split).
- The generator recorded zero exact feature-fingerprint overlap, zero template-ID overlap, and disjoint task groups across splits.
- Dataset aggregate SHA-256: `4e77b26bf3173835abcfceb5138d4059d620bd59cf41b70b57ff625b6ab5b797`.
- CPU-only NumPy multinomial logistic regression used two threads. Training read development and validation only; `frozenDataLoaded` was `false`.
- Best validation intent accuracy: `93.9453%` at epoch 47.
- Candidate checkpoint: `training/checkpoints/flash-gen2.1-intent/flash-gen2.1-natural-language-core-pilot-03/best-epoch-0047/` (the referenced metadata and weights are tracked with the inference pointer).
- Candidate weights SHA-256: `1dcdd682f2600846e734d795e9981ff37a44572d444270db90f3b0dcfe44d003`.

## One-time synthetic frozen result

The one-time 512-example holdout evaluation is recorded in `flash-gen2.1-intent-evaluation-03.json`; the `.frozen-opened` marker records its single permitted opening.

| Metric | Result | Pre-registered minimum | Gate |
|---|---:|---:|---|
| Intent accuracy | 90.04% (461/512) | 90% | Pass |
| Exact task-schema accuracy | 85.16% (436/512) | 85% | Pass |
| English intent accuracy | 90.63% (232/256) | 85% | Pass |
| Chinese intent accuracy | 89.45% (229/256) | 85% | Pass |
| Unsupported exact no-tool handling | 97.66% (125/128) | 95% | Pass |
| Clarification recall | 98.75% (158/160) | 90% | Pass |

Overall result: **passed the pre-registered synthetic training-only gates**, narrowly on intent and exact-schema accuracy. Per-intent results show areas that the aggregate gates hide: clarify intent accuracy was `77.34%` (99/128), clarify exact-schema accuracy `72.66%` (93/128), and evidence exact-schema accuracy `81.25%` (104/128). These results do not establish performance on real user utterances.

The frozen split is now spent: do not tune against it or present another evaluation on it as independent. Any future tuning/evaluation requires a new experiment ID and a new frozen set.

## Release status and boundaries

- At evaluation time, no pointer or API/UI integration existed. Afterward, a separate explicit user request authorized a proposal-only pointer and API/UI integration.
- The ignored local candidate had not persisted into the follow-up workspace. It was deterministically reconstructed: the generated dataset aggregate SHA-256 and the trained weights SHA-256 exactly match the one-time evaluation report. The retraining command read development and validation only (`frozenDataLoaded: false`); no frozen file was read, and the evaluator was not rerun.
- `training/checkpoints/flash-gen2.1-intent/experimental.json` now points to the exact evaluated candidate. The pointer is constrained to `proposal-only`, `executionEnabled: false`, and `defaultPolicy: rule-based`; it verifies the plan, evaluation report hash, one-time marker, metadata, and weights checksum before serving inference.
- The opt-in API is `/api/gen2/intent/v21`; the Problem Solver UI shows a separate “Draft proposal · Flash Gen2.1” action and a copy-only schema review panel. The proposal is not inserted into the run configuration or automatically submitted.
- Rule-Based remains the default. No automatic task execution, database configuration, or production promotion occurred. Real-utterance evaluation and review are still required before broader use.
- The generated dataset and redundant epoch checkpoints remain ignored local artifacts. The inference pointer and only the referenced best-epoch metadata/weights are tracked so the authorized endpoint remains reproducible.

## Code checks

- Full-project `npm run typecheck`, `npm run lint`, and production `npm run build`: passed. The build used a build-only placeholder `DATABASE_URL`; no database connection was made. Route file-tracing includes only the pointer, candidate, plan, evaluation report, and one-time marker required by the Gen2.1 API.
- Gen2.1 and related existing Gen2/API tests: 28/28 passed. Python `py_compile` and `git diff --check`: passed.
- A broader non-database test selection previously had 40 passes and one unrelated existing failure: `foundation.test.ts` expects the Flash local preview to be available, but the current workspace has no matching pre-existing Flash Gen1 policy checkpoint/pointer. No legacy model status was changed to satisfy that expectation. The database test was not run; no `DATABASE_URL` was configured.
