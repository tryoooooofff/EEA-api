# Flash Gen2 intent pilot — evaluation notes

Experiment: `eaa-flash-gen2-intent-user-needs-20261122-01`

Model: `flash-gen2-intent`

Scope: narrow English/Chinese routing into existing local tools (math, allowlisted document evidence/checks, MiniWorld, mixed tasks), explicit clarification, and no-tool handling for unsupported requests. This is a synthetic, template-based pilot—not evidence of open-domain language understanding.

## Data and training

- Independent development, validation, and public frozen splits: 672 examples each (96 per intent; 336 per language per split).
- The generator checked within-split and cross-split feature fingerprints and template IDs; it completed with no overlap.
- CPU training used two threads. Training read development only, selected on validation, and reported `frozenDataLoaded: false`.
- Best validation intent accuracy: `0.9955357` at epoch 248.
- Dataset aggregate SHA-256: `15001751710c66dab47f99c61057b8c21f1af6bfae0ae962c28875274436654d`.

## Frozen result and gate

The original, one-time frozen report is `flash-gen2-intent-evaluation.json` (`eaa-gen2-intent-frozen-v1`; 672 examples):

| Metric | Result | Gate |
|---|---:|---:|
| Intent accuracy | 98.96% | Pass (minimum 85%) |
| English intent accuracy | 98.21% | Pass (minimum 80%) |
| Chinese intent accuracy | 99.70% | Pass (minimum 80%) |
| Exact schema accuracy, v1 scorer | 58.04% | Fail (minimum 80%) |
| Unsupported exact no-tool handling | 72/96 = 75.00% | Fail (minimum 95%) |

The unsupported *intent label* was classified correctly on 96/96 examples, but only 72/96 also produced the expected exact no-tool proposal. The stricter unsupported-handling gate therefore fails.

### Scoring caveat

After this one-time evaluation, a scorer bug was found: v1 required `needsClarification === false` for every exact-schema match, which incorrectly counted correctly predicted `clarify` examples as schema failures. The evaluator source now uses v2 semantics (an expected `clarify` must have `needsClarification === true`) and refuses to overwrite an existing report or reopen a frozen evaluation. The frozen set was **not** rerun.

For interpretation only—not as a new frozen evaluation—the v1 per-intent counts show 93 correctly classified `clarify` rows whose proposal uses the expected ambiguous schema. Crediting those rows changes the derived exact-schema tally from 390/672 to 483/672 (71.88%), still below the 80% gate. The stored v1 report remains unchanged and is the official one-time run record.

## Release status and boundaries

- Overall gate: **failed**. No `training/checkpoints/flash-gen2-intent/experimental.json` pointer was created; the inference API remains unavailable and the workspace does not expose the pilot as an active capability.
- No execution, persistence, database configuration, default-policy change, or production promotion was performed. Rule-Based remains the default.
- The trained candidate is retained locally under `training/checkpoints/flash-gen2-intent/flash-gen2-intent-user-needs-pilot-01/`; generated datasets and checkpoints are ignored by Git. A future experiment must use a new experiment ID and a new frozen set rather than reusing this one.

## Code checks

- `npm run typecheck`, `npm run lint`, Python `py_compile`, and `git diff --check`: passed.
- Focused non-database TypeScript tests: 36/36 passed. The all-tests command cannot run `tests/database.test.ts` without `DATABASE_URL`, consistent with the no-database choice.
- Production build passed with a build-only placeholder `DATABASE_URL`; this is not a database connection or integration test.
