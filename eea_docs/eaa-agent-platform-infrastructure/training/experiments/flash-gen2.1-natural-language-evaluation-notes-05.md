# Flash Gen2.1 continued optimization — pilot-05

- Experiment: `eaa-flash-gen2.1-natural-language-core-pilot-05`
- Model version: `flash-gen2.1-natural-language-router-pilot-03`
- Plan: `flash-gen2.1-natural-language-plan-05.json`

## Scope and safety

Pilot-05 is a training/evaluation-only attempt to improve the bounded English/Chinese router for explicit arithmetic and allowlisted project-document evidence requests. It still does not generate free-form answers or execute tasks. Its inference candidate was **not** installed in the API or pointer. The existing pilot-03 experimental pointer remains active, proposals remain review-only, and Rule-Based remains the default.

No pilot-03 or pilot-04 frozen data was read, used for training, or re-evaluated. Pilot-05's own frozen split was opened once by the evaluator after model selection. It must not be reopened or used to tune this or another model.

## Candidate and validation-only selection

- V2 representation: 1,024 character n-gram buckets, 448 word/Chinese-character n-gram buckets, and 64 route-cue indicators; 1,536 features and 4 labels.
- Pilot-05 dataset aggregate SHA-256: `18a0a5d9a2d28664e7824b124d7350d032882c0a265ee210a912deb7ceaa8668`.
- Development and validation each contain 640 balanced synthetic examples; training reports `frozenDataLoaded: false` and reads only those two splits.
- Best validation checkpoint: epoch 104; intent accuracy `0.9765625`, validation loss `0.08795931935310364`; CPU-only training took about 0.33 seconds.
- Weights SHA-256: `a3781b8e962290abf7e2c996e95ec0678cbd4c19a782fec0424fc345ab2e45ee`.
- The minimum proposal confidence was selected on pilot-05 validation only (`0.35`). At that setting: intent accuracy `0.9765625`, exact-schema accuracy `0.9765625`, English `0.978125`, Chinese `0.975`, unsupported exact no-tool `0.975`, and clarification recall `0.953125`. These are validation results, not independent evaluation results.
- Pilot-04 was a validation-only 512-feature iteration. On its own validation split it reached intent accuracy `0.915625` and exact schema accuracy `0.8953125`; its unopened frozen file was not evaluated or used by pilot-05.

## One-time pilot-05 synthetic frozen result

The one-time result and `.frozen-opened` marker are retained in `flash-gen2.1-intent-evaluation-05.json` and `flash-gen2.1-intent-evaluation-05.json.frozen-opened`.

| Metric | Pilot-05 result | Registered minimum | Gate |
|---|---:|---:|---|
| Intent accuracy | 93.44% (598/640) | 93% | Pass |
| Exact task-schema accuracy | 91.41% (585/640) | 88% | Pass |
| English intent accuracy | 90.94% (291/320) | 90% | Pass |
| Chinese intent accuracy | 95.94% (307/320) | 90% | Pass |
| Minimum per-intent accuracy | 82.5% (clarify) | 82% | Pass |
| Minimum per-intent exact-schema accuracy | 82.5% (clarify) | 80% | Pass |
| Unsupported exact no-tool handling | 92.50% (148/160) | 97% | **Fail** |
| Clarification recall | 91.67% (176/192) | 95% | **Fail** |

Overall result: **failed the registered synthetic frozen gate**. The candidate was not wired into the API, and no changes were made in response to frozen-set cases. In particular, do not tune on the failure cases in the report or treat the validation-to-frozen gap as real-user performance.

A few exploratory non-evaluation probes on the candidate routed project-document lookups to `evidence`; an online Prague-weather probe still chose the `calculate` label at low confidence, and the bounded proposal parser asked for clarification because there was no arithmetic expression. These probes are not a real-utterance test set and are not evidence of generalization.

## Code and reproducibility notes

- `src/lib/eaa/gen2-intent-v21.ts` retains the existing V1 encoder/default confidence behavior for the active pilot-03 API and adds a separate V2 feature encoder/predictor for offline experiments.
- The generator, trainer, and one-time evaluator now accept versioned experiment plans and architectures. V1 remains compatible; V2 metadata is versioned and candidate-specific.
- The pilot-05 dataset and candidate checkpoints are local ignored artifacts; the plan, evaluation report, one-time marker, and these notes are retained in Git. No new pointer or database configuration was created.
- Any future experiment requires its own experiment ID and fresh dataset/frozen split. The pilot-03, pilot-04, and pilot-05 frozen splits are not tuning data.
