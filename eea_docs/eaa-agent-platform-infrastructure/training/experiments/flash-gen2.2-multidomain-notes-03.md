# Flash Gen2.2 Bilingual Multi-Domain Intent Experiment — Pilot 03 Notes

- **Experiment ID**: `eaa-flash-gen2.2-multidomain-intent-20261124-03`
- **Plan**: `training/experiments/flash-gen2.2-multidomain-plan-03.json`
- **Dataset**: `training/artifacts/flash-gen2.2-multidomain-colloquial-03` (`datasetSha256: f3a8a9ef6560a05ebdec1608535bc5cccb156ceb02090d30795ae0fd5713d7e6`, `--variant v3`, disjoint from Pilot-01 and Pilot-02 frozen splits; `4704` dev / `1120` val / `1120` frozen)
- **Model Runs (3 random seeds on 2 CPU threads, no GPU)**:
  - Seed `20261126` (`flash-gen2.2-multidomain-run-03-seed1`, selected on validation for lowest val loss): best epoch `53`, validation intent `100.00%` (`1120/1120`), validation exact schema `100.00%` (`1120/1120`), validation loss `0.000012`, `38.20s`
  - Seed `20261127` (`flash-gen2.2-multidomain-run-03-seed2`): best epoch `72`, validation intent `100.00%` (`1120/1120`), validation loss `0.000015`, `38.15s`
  - Seed `20261128` (`flash-gen2.2-multidomain-run-03-seed3`): best epoch `52`, validation intent `100.00%` (`1120/1120`), validation loss `0.000017`, `35.14s`
- **One-Time Frozen Holdout Report**: `training/experiments/flash-gen2.2-intent-evaluation-03.json` (`training/artifacts/flash-gen2.2-multidomain-colloquial-03/frozen.jsonl.frozen-opened` written; Pilot-03 frozen split permanently sealed from further reuse)

## Frozen Evaluation Summary

| Metric | Value | Target Gate | Status |
|---|---:|---:|---|
| Overall Intent Accuracy | `96.79%` (`1084/1120`) | `>= 96.0%` | Pass |
| Exact Schema & Slot Accuracy | `92.32%` (`1034/1120`) | `>= 93.0%` | Fail (`-0.68%`) |
| English Intent Accuracy | `95.18%` (`533/560`) | `>= 94.0%` | Pass |
| Chinese Intent Accuracy | `98.39%` (`551/560`) | `>= 94.0%` | Pass |
| Unsupported Accuracy | `95.00%` (`152/160`) | `>= 96.0%` | Fail (`-1.00%`) |
| Clarification Recall | `83.13%` (`+20.6%` over Pilot-02) | `>= 92.0%` | Fail |
| Clarification Precision | `93.01%` | diagnostic | — |
| Promotion Pointer Created | `false` | `false` (training-only) | Not Promoted |

### Per-Intent Breakdown (160 frozen examples per class)

| Intent | Intent Accuracy | Exact Schema Accuracy |
|---|---:|---:|
| `calculate` | `100.00%` | `100.00%` |
| `file_check` | `100.00%` | `100.00%` |
| `miniworld` | `100.00%` | `100.00%` |
| `mixed` | `100.00%` | `100.00%` |
| `unsupported` | `100.00%` | `95.00%` (`152/160`) |
| `evidence` | `95.00%` (`152/160`) | `68.75%` (`110/160`) |
| `clarify` | `82.50%` (`132/160`) | `82.50%` (`132/160`) |

## Root-Cause Postmortem (86 total failures across 1,120 unseen examples)

1. **`clarify -> unsupported` cue over-triggering (`25` / `86` failures)**:
   - `20` English failures came from two overly broad substrings in `hasUnsupportedOther` / `cues[27]`: `clean up` (matched `"clean up this hanging detail"`) and bare `summarize` (matched `"look inside BENCHMARKS.md and summarize everything in it"`). All `60` remaining unseen English `clarify` utterances passed `100%`!
2. **`unsupported` `data_analysis` regex collision (`8` / `86` failures)**:
   - `/画.{0,4}图/` matched `"插画图片"` (`"illustration image"`), routing image generation to `"data_analysis"` instead of `"unsupported"`.
3. **`evidence` slot & topic extraction gaps (`49` / `86` failures)**:
   - `"show me the passage in <doc> explaining <topic>"` captured `"the passage"` before reaching the `explaining` pattern (`10` failures).
   - `"could you cite <doc> on <topic>"` missed `cite <doc> on` (`9` failures: `7` routed to `clarify`, `2` schema misses).
   - Chinese `"请引用 <doc> 中探讨 <topic> 的那段话"` left leading `"探讨 "` (`10` failures), `"<doc> 里面对 <topic> 是怎么写的"` left trailing `" 是"` (`9` failures), `"关于 <topic> 的介绍"` left trailing `" 的介绍"` (`10` failures), and `"：文档"` lacked Chinese colon `：` in `hasProjectDocsAlias` (`1` failure).

## Next Cycle (`pilot-04`)

- Apply all parser/cue precision fixes (`画.{0,4}(?:统计图|折线图|柱状图|图表|趋势图)`, scoped `clean up temp/cache/files`, scoped `summarize article/book`, `：文档`, `cite <doc> on`, `show me the passage in <doc> explaining`, and Chinese `探讨`/`的介绍`/`是` cleanups).
- Generate and evaluate on a fresh disjoint `--variant v4` holdout (`flash-gen2.2-multidomain-colloquial-04` / `flash-gen2.2-multidomain-plan-04.json`) with completely new unseen frozen templates, topics, needles, unsupported items, and vague phrases.
