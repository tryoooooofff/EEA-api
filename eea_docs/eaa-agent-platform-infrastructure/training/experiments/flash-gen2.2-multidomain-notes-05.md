# Flash Gen2.2 Bilingual Multi-Domain Intent Experiment — Pilot 05 Notes (Gate Passed)

- **Experiment ID**: `eaa-flash-gen2.2-multidomain-intent-20261124-05`
- **Plan**: `training/experiments/flash-gen2.2-multidomain-plan-05.json`
- **Dataset**: `training/artifacts/flash-gen2.2-multidomain-colloquial-05` (`datasetSha256: 9caadcde4c4d53d98173b98403b1b67aef74d05a11aa8bd5a909d50e0195f051`, `--variant v5`, completely disjoint from Pilot-01 through Pilot-04 frozen splits; `6048` dev / `1120` val / `1120` frozen; zero duplicate feature fingerprints or template overlap across splits)
- **Model**: Flash-scale 3-layer ReLU MLP (`[2048, 256, 128, 7]`, `558,343` parameters, `encoderVersion: char-word-l2norm-struct-cues-v6`)
- **Model Runs (3 random seeds on 2 CPU threads, no GPU)**:
  - Seed `20261128` (`flash-gen2.2-multidomain-run-05-seed1`, selected on validation for lowest val loss): best epoch `47`, validation intent `100.00%` (`1120/1120`), validation exact schema `100.00%` (`1120/1120`), validation loss `0.000010` (`9.76e-06`), `42.31s`, `weightsSha256: 027b6af05ae7cea5`
  - Seed `20261129` (`flash-gen2.2-multidomain-run-05-seed2`): best epoch `13`, validation intent `100.00%` (`1120/1120`), validation loss `0.000115`, `22.85s`
  - Seed `20261130` (`flash-gen2.2-multidomain-run-05-seed3`): best epoch `29`, validation intent `100.00%` (`1120/1120`), validation loss `0.000041`, `31.67s`
- **One-Time Frozen Holdout Report**: `training/experiments/flash-gen2.2-intent-evaluation-05.json` (`training/experiments/flash-gen2.2-intent-evaluation-05.json.frozen-opened` and dataset marker written; Pilot-05 frozen split permanently sealed and never modified or reused)

## Frozen Evaluation Summary (`gate: "passed-training-only"`)

| Metric | Value | Target Gate | Status |
|---|---:|---:|---|
| Overall Intent Accuracy | `99.55%` (`1115/1120`) | `>= 98.0%` | **Pass** |
| Exact Schema & Slot Accuracy | `98.66%` (`1105/1120`) | `>= 96.0%` | **Pass** |
| English Intent Accuracy | `100.00%` (`560/560`) | `>= 96.0%` | **Pass** |
| Chinese Intent Accuracy | `99.11%` (`555/560`) | `>= 96.0%` | **Pass** |
| Unsupported Exact No-Tool Accuracy | `96.88%` (`155/160`) | `>= 96.0%` | **Pass** |
| Clarification Recall | `100.00%` (`160/160`) | `>= 92.0%` | **Pass** |
| Clarification Precision | `91.43%` | diagnostic | — |
| Per-Intent Gates (`>= 94%` intent & `>= 90%` exact schema across all 7 domains) | min `96.88%` intent / min `93.75%` exact schema | `>= 94.0%` / `>= 90.0%` | **Pass (all 7)** |
| Promotion Pointer Created | `false` | `false` (training-only) | Not Promoted |

### Per-Intent Breakdown (`160` unseen frozen examples per class)

| Intent | Intent Accuracy | Exact Schema Accuracy |
|---|---:|---:|
| `calculate` | `100.00%` (`160/160`) | `100.00%` (`160/160`) |
| `evidence` | `100.00%` (`160/160`) | `93.75%` (`150/160`) |
| `file_check` | `100.00%` (`160/160`) | `100.00%` (`160/160`) |
| `miniworld` | `100.00%` (`160/160`) | `100.00%` (`160/160`) |
| `mixed` | `100.00%` (`160/160`) | `100.00%` (`160/160`) |
| `unsupported` | `96.88%` (`155/160`) | `96.88%` (`155/160`) |
| `clarify` | `100.00%` (`160/160`) | `100.00%` (`160/160`) |

## Multi-Pilot Trajectory (Pilot-01 -> Pilot-05, each evaluated once on an unseen frozen split)

| Pilot | Dev Rows | Frozen Intent | Exact Schema | EN Intent | ZH Intent | Unsupported | Clarify Recall | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Pilot-01 (`v1`) | `3,360` | `95.98%` | `93.04%` | `95.36%` | `96.61%` | `96.88%` | `94.38%` | Failed |
| Pilot-02 (`v2`) | `4,032` | `94.11%` | `89.02%` | `92.68%` | `95.54%` | `90.63%` | `78.13%` | Failed |
| Pilot-03 (`v3`) | `4,704` | `96.79%` | `92.32%` | `95.18%` | `98.39%` | `95.00%` | `83.13%` | Failed |
| Pilot-04 (`v4`) | `5,376` | `98.93%` | `97.95%` | `100.00%` | `97.86%` | `98.13%` | `100.00%` | Failed (`evidence` schema `87.5%`) |
| **Pilot-05 (`v5`)** | `6,048` | **`99.55%`** | **`98.66%`** | **`100.00%`** | **`99.11%`** | **`96.88%`** | **`100.00%`** | **`passed-training-only`** |

## Key Engineering Lessons Verified

1. **Quoted-span masking + L2 block normalization**: Unit-L2 normalizing the hashed character (`1024`-dim) and word/Han (`896`-dim) blocks prevents ~150 sparse n-gram hits from drowning out the `128`-dim structural/capability cue block, lifting unseen `clarify` recall from `78.13%` (`pilot-02`) to `100.00%` (`pilot-04` and `pilot-05`).
2. **Context-scoped math token masking**: Development slot auditing on `pilot-05` surfaced `(7 × 7) + 17` colliding with unconditional `7x7` grid masking; restricting `7x7` -> `<grid>` replacement to MiniWorld/grid context restored `6048/6048` development and `1120/1120` validation exact schema accuracy without hardcoding any phrase.
3. **Diagnostic notes on remaining 15 frozen-05 cases (frozen-05 remains permanently sealed)**:
   - `10` English `evidence` schema misses (`frozen-en-evidence-7-*`) correctly classified as `evidence` (`160/160`, `100%`) with `"for documented support on <topic>"` outside the topic extractor's `for ... on` clause.
   - `5` Chinese `unsupported` misses (`frozen-zh-unsupported-*-*`) used the classifier word `"一封"` (`"发一封邮件..."`) not matched by `发(?:送|个)? 邮件`.

## Release Posture

- `inferencePointerCreated: false`; no inference pointer was registered, **Rule-Based remains the default**, no API/UI behavior was altered, no database writes occur, and no automatic execution or production promotion takes place.
- Pilot-05 establishes that a `558,343`-parameter Flash-scale bilingual 3-layer MLP paired with deterministic schema extraction meets strict holdout gates on synthetic colloquial English and Chinese inputs (`~42s` per seed on 2 CPUs, sub-millisecond inference). Any production promotion or pointer registration requires a separate authorization review and real unscripted user evaluation beyond synthetic templates.
