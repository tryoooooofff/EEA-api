# Flash Gen2.2 multi-domain bilingual intent — pilot-01

- Experiment: `eaa-flash-gen2.2-multidomain-intent-20261124-01`
- Model: `flash-gen2.2-intent` (`flash-gen2.2-bilingual-mlp-pilot-01`)
- Architecture: `[2048, 256, 128, 7]` 3-layer ReLU MLP (`558,343` float32 parameters, `2,233,372` bytes)
- Plan: `training/experiments/flash-gen2.2-multidomain-plan.json`

## Scope and governance

Pilot-01 evaluates whether a Flash-scale (`~558k` parameter) multi-layer neural network trained on 2 CPU cores can route colloquial English/Chinese natural language across all 7 EAA intents (`calculate`, `evidence`, `file_check`, `miniworld`, `mixed`, `unsupported`, `clarify`) and emit verified `eaa-gen2-task-v1` proposals without executing tools or writing memory.

No experimental inference pointer was created (`inferencePointerCreated: false`). Rule-Based remains default and Studio/API training remains disabled.

## Training and validation selection (2 CPUs, no GPU)

- Dataset (`flash-gen2.2-multidomain-colloquial-01`, aggregate SHA-256 `6e9feee9d79c6e1758a9e4f72a63f8d564d483504c6851b2d60f203719f431cb`):
  - `development`: 3,360 rows (480/intent, 1,680 EN / 1,680 ZH, 280 templates, 0 duplicate feature fingerprints)
  - `validation`: 1,120 rows (160/intent, 560 EN / 560 ZH, 112 templates, 0 duplicate feature fingerprints)
  - `frozen`: 1,120 rows (opened once after validation selection; `frozenDataLoaded: false` during training)
- Optimizer: AdamW with input feature dropout (`0.15` text / `0.05` cues), hidden dropout (`0.30`, `0.20`), and cosine LR decay.
- Training wall time on 2 CPU threads: **10.67 seconds** (early-stopped epoch 31; best epoch 11).
- Validation selection metrics (`1,120` rows): `98.75%` intent accuracy (`1,106/1,120`), `98.66%` exact schema accuracy (`1,105/1,120`), `100%` on `calculate`, `file_check`, `miniworld`, and `mixed`.

## One-time frozen evaluation result (`flash-gen2.2-intent-evaluation-01.json`)

The frozen split was opened once after training; its marker is preserved in `flash-gen2.2-intent-evaluation-01.json.frozen-opened`.

| Metric | Pilot-01 Frozen | Pre-registered Gate | Result |
|---|---:|---:|---|
| Overall intent accuracy | **95.98%** (1,075/1,120) | >= 94.0% | Pass |
| Exact `eaa-gen2-task-v1` schema accuracy | **93.04%** (1,042/1,120) | >= 90.0% | Pass |
| English intent accuracy | **96.79%** (542/560) | >= 92.0% | Pass |
| Chinese intent accuracy | **95.18%** (533/560) | >= 92.0% | Pass |
| `calculate` (intent / schema) | **100.0% / 100.0%** | >= 88% / 82% | Pass |
| `file_check` (intent / schema) | **100.0% / 100.0%** | >= 88% / 82% | Pass |
| `miniworld` (intent / schema) | **100.0% / 100.0%** | >= 88% / 82% | Pass |
| `mixed` (intent / schema) | **100.0% / 100.0%** | >= 88% / 82% | Pass |
| `evidence` (intent / schema) | 93.75% / **78.13%** | >= 88% / 82% | **Fail (schema)** |
| `unsupported` exact no-tool handling | 100.0% intent / **95.00%** schema | >= 96.0% | **Fail (domain label)** |
| `clarify` recall | **78.13%** (125/160) | >= 92.0% | **Fail** |

Overall result: **failed pre-registered gate** (78 failure cases preserved in `flash-gen2.2-intent-evaluation-01.json`). No pointer was installed, and this frozen split will never be reopened or tuned against.

## Postmortem diagnosis

1. **`evidence` slot parsing (25 schema misses despite `93.75%` intent accuracy):** `extractGen2IntentV22Topic` missed `"sourced excerpt on <topic> from <doc>"`, `"look through <doc> and quote <topic>"`, and trailing `"的文档出处"`.
2. **`unsupported` domain categorization (8 schema misses despite `100.0%` intent accuracy):** `"send an email reminder"` was classified as `writing` (`email`) instead of external action `unsupported`.
3. **`clarify` paraphrase recall (`78.13%`):** Limited template variety for underspecified English requests (`"needs work"`, `"finish up"`, `"left ... open"`) and underspecified document reads (`"能读一下 ... 告诉我内容吗"`) caused `17` unsupported and `18` evidence confusions.
