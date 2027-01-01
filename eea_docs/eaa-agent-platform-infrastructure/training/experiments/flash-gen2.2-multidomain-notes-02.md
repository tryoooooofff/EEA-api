# Flash Gen2.2 Bilingual Multi-Domain Intent Experiment — Pilot 02 Notes

- **Experiment ID**: `eaa-flash-gen2.2-multidomain-intent-20261124-02`
- **Plan**: `training/experiments/flash-gen2.2-multidomain-plan-02.json`
- **Dataset**: `training/artifacts/flash-gen2.2-multidomain-colloquial-02` (`datasetSha256: 76ea32a98fd04267dba274f97f4e64bbc60a9ca8054bdd3a823591470ff92d86`, `--variant v2`, completely disjoint frozen split from Pilot-01)
- **Model Runs (3 random seeds on 2 CPU threads, no GPU)**:
  - Seed `20261125` (`flash-gen2.2-multidomain-run-02`): best epoch `6`, validation intent `99.29%` (`1112/1120`), validation exact schema `99.11%` (`1110/1120`), validation loss `0.036515`, `10.74s`
  - Seed `20261126` (`flash-gen2.2-multidomain-run-02-seed2`): best epoch `6`, validation intent `98.39%`, validation loss `0.042087`, `10.35s`
  - Seed `20261127` (`flash-gen2.2-multidomain-run-02-seed3`, selected on validation prior to opening frozen): best epoch `7`, validation intent `99.46%` (`1114/1120`), validation loss `0.028818`, `11.05s`
  - Multi-seed validation mean: `99.05%` (`std: 0.47%`)
- **One-Time Frozen Holdout Report**: `training/experiments/flash-gen2.2-intent-evaluation-02.json` (`training/artifacts/flash-gen2.2-multidomain-colloquial-02/frozen.jsonl.frozen-opened` written; Pilot-02 frozen split permanently sealed from further reuse)

## Frozen Evaluation Summary

| Metric | Value | Target Gate | Status |
|---|---:|---:|---|
| Overall Intent Accuracy | `94.11%` (`1054/1120`) | `>= 94.0%` | Pass |
| Exact Schema & Slot Accuracy | `89.02%` (`997/1120`) | `>= 90.0%` | Fail |
| English Intent Accuracy | `91.43%` (`512/560`) | `>= 92.0%` | Fail |
| Chinese Intent Accuracy | `96.79%` (`542/560`) | `>= 92.0%` | Pass |
| Unsupported Accuracy | `100.00%` (`160/160`) | `>= 96.0%` | Pass |
| Clarification Recall | `65.63%` | `>= 92.0%` | Fail |
| Clarification Precision | `80.15%` | `>= 85.0%` (diagnostic) | — |
| Promotion Pointer Created | `false` | `false` (training-only) | Not Promoted |

### Per-Intent Breakdown (160 frozen examples per class)

| Intent | Intent Accuracy | Exact Schema Accuracy |
|---|---:|---:|
| `calculate` | `100.00%` | `100.00%` |
| `file_check` | `100.00%` | `100.00%` |
| `miniworld` | `100.00%` | `100.00%` |
| `mixed` | `100.00%` | `100.00%` |
| `unsupported` | `100.00%` | `100.00%` |
| `evidence` | `96.25%` (`154/160`) | `60.63%` (`97/160`) |
| `clarify` | `62.50%` (`100/160`) | `62.50%` (`100/160`) |

## Root-Cause Postmortem

1. **`clarify -> unsupported` OOD collapse (`55` / `123` failures)**:
   - Because `unsupported` acts as the unconstrained open-set default across 20 unrelated domains and `1920` binary text n-grams (`~150` active `1.0` bits, L2 norm `~12.2`) dwarf the crisp `[1920..2048)` structural cues (`~6` active `1.0` bits), unseen English/Chinese phrasing around vague requests (`"There's an unclear part around ...—could you look at it?"`, `"把这几个待算的数算出来"`, `"关于...这块我还没决定好，你看着弄下"`) fell into `unsupported` at high confidence even with zero out-of-scope capability markers.
2. **`evidence` slot extraction gaps on unseen `pilot-02` templates (`57` / `123` failures)**:
   - `"Point me to the part of <doc> covering <topic>"` and `"Which paragraph of <doc> explains <topic>?"` lacked `point ... to ... covering` and `paragraph` in `extractGen2IntentV22Topic` (`25` failures).
   - `"给我看看 <doc> 讨论 <topic> 的原文内容"` left multi-word suffix `"的原文内容"` attached because `cleanTopic` matched single suffixes (`29` failures).
   - `extractGen2IntentV22File` used `/\b(?:benchmarks?|...)\b/.test(pattern.source)` where literal `\b` in `pattern.source` prevented matching, misrouting `"project documentation ... benchmark split isolation"` to `BENCHMARKS.md` (`3` failures).

## Next Cycle (`pilot-03`)

- Normalize hashed character and word buckets `[0..1920)` to unit L2 norm separately so unseen filler words cannot overwhelm structural cues, add explicit absent-capability + absent-slot clarification cue (`cues[49]`), and broaden unsupported/clarify cue coverage plus L2 weight decay (`1e-4`).
- Fix `GENERIC_COLLISION_FILES.has(file)` and the 3 general evidence topic patterns (`point me to ... covering`, `which paragraph`, `对 ... 说了些什么`, multi-word ZH suffixes).
- Train and evaluate on a fresh disjoint `--variant v3` split (`flash-gen2.2-multidomain-colloquial-03` / `flash-gen2.2-multidomain-plan-03.json`).
