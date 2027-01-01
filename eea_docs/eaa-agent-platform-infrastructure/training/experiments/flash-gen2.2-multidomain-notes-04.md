# Flash Gen2.2 Bilingual Multi-Domain Intent Experiment — Pilot 04 Notes

- **Experiment ID**: `eaa-flash-gen2.2-multidomain-intent-20261124-04`
- **Plan**: `training/experiments/flash-gen2.2-multidomain-plan-04.json`
- **Dataset**: `training/artifacts/flash-gen2.2-multidomain-colloquial-04` (`datasetSha256: ceaaa3beee0d44a3bf46b8767781d7105ca67933aaae0cfbff16f283cc1699d3`, `--variant v4`, completely disjoint from Pilot-01, Pilot-02, and Pilot-03 frozen splits; `5376` dev / `1120` val / `1120` frozen)
- **Model Runs (3 random seeds on 2 CPU threads, no GPU)**:
  - Seed `20261127` (`flash-gen2.2-multidomain-run-04-seed1`): best epoch `28`, validation intent `100.00%` (`1120/1120`), validation loss `0.000069`, `26.27s`
  - Seed `20261128` (`flash-gen2.2-multidomain-run-04-seed2`, selected on validation for lowest val loss): best epoch `45`, validation intent `100.00%` (`1120/1120`), validation exact schema `100.00%` (`1120/1120`), validation loss `0.000015`, `39.35s`
  - Seed `20261129` (`flash-gen2.2-multidomain-run-04-seed3`): best epoch `31`, validation intent `100.00%` (`1120/1120`), validation loss `0.000034`, `32.61s`
- **One-Time Frozen Holdout Report**: `training/experiments/flash-gen2.2-intent-evaluation-04.json` (`training/artifacts/flash-gen2.2-multidomain-colloquial-04/frozen.jsonl.frozen-opened` written; Pilot-04 frozen split permanently sealed from further reuse)

## Frozen Evaluation Summary

| Metric | Value | Target Gate | Status |
|---|---:|---:|---|
| Overall Intent Accuracy | `98.93%` (`1108/1120`) | `>= 98.0%` | **Pass** |
| Exact Schema & Slot Accuracy | `97.95%` (`1097/1120`) | `>= 96.0%` | **Pass** |
| English Intent Accuracy | `100.00%` (`560/560`) | `>= 96.0%` | **Pass** |
| Chinese Intent Accuracy | `97.86%` (`548/560`) | `>= 96.0%` | **Pass** |
| Unsupported Accuracy | `98.13%` (`157/160`) | `>= 96.0%` | **Pass** |
| Clarification Recall | `100.00%` (`160/160`) | `>= 92.0%` | **Pass** |
| Clarification Precision | `93.57%` | diagnostic | — |
| Per-Intent Gate (`>= 94%` intent / `>= 90%` schema) | `evidence` exact schema `87.50%` (`-2.5%`) | `>= 90.0%` | Fail (only 1 sub-gate) |
| Promotion Pointer Created | `false` | `false` (training-only) | Not Promoted |

### Per-Intent Breakdown (160 frozen examples per class)

| Intent | Intent Accuracy | Exact Schema Accuracy |
|---|---:|---:|
| `calculate` | `100.00%` (`160/160`) | `100.00%` (`160/160`) |
| `file_check` | `100.00%` (`160/160`) | `100.00%` (`160/160`) |
| `miniworld` | `100.00%` (`160/160`) | `100.00%` (`160/160`) |
| `mixed` | `100.00%` (`160/160`) | `100.00%` (`160/160`) |
| `clarify` | `100.00%` (`160/160`) | `100.00%` (`160/160`) |
| `unsupported` | `98.13%` (`157/160`) | `98.13%` (`157/160`) |
| `evidence` | `94.38%` (`151/160`) | `87.50%` (`140/160`) |

## Root-Cause Postmortem (All 23 failures across 1,120 unseen examples)

1. **`any reference to <topic>` prefix (`10` / `23` failures)**:
   - `"check <doc> for any reference to <topic>"` captured `"any reference to <topic>"` because `cleanTopic` lacked `(?:any\s+)?references?\s+(?:to|about|on)`.
2. **Chinese `"对 <topic> 的说明"` pattern (`10` / `23` failures)**:
   - `"请看下 <doc> 对 <topic> 的说明"` missed `的(?:说明|介绍|解释|讨论)` in the `<doc> 对 <topic> ...` extractor rule, setting `hasTopic = 0` and flipping the structural missing-topic clarify cue `cues[43] = 1`.
3. **Chinese `"照片"` in `hasUnsupportedOther` (`3` / `23` failures)**:
   - English `"photo"` was covered in `hasUnsupportedOther`, while Chinese `"照片"` (alongside `"图片"`) was missing, letting `"生成一张城市夜景霓虹灯的高清照片"` fall into `clarify`.

## Next Cycle (`pilot-05`)

- Fix all three precision items (`(?:any\s+)?references?\s+(?:to|about|on)`, `<doc> 对 <topic> 的(?:说明|介绍|解释|讨论|内容|描述)`, and `照片|写真|渲染` in Chinese `hasUnsupportedOther`).
- Generate and run a 3-seed training + one-time frozen evaluation on a fresh disjoint `--variant v5` holdout (`flash-gen2.2-multidomain-colloquial-05` / `flash-gen2.2-multidomain-plan-05.json`).
