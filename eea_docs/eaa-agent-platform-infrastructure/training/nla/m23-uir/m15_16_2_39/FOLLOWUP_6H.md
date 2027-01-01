# Six-hour result-guided follow-up

All work in this note used existing non-final data and the same limited open development sets. The expanded model has 95,377,152 parameters; there was no synchronized 20M control arm, so these runs do not isolate a causal parameter-count effect.

## Prior 3h expansion run

- Initialized from the frozen v35 20M checkpoint; reached global step **55,630** after **3,165 updates** and **10,200.6 training seconds**. The weights and Adam state for this intermediate 3h point remained under `/tmp/eea_parameter_scale_3h/large95m` and were not archived; the later Git archive contains only the final 6h follow-up checkpoint.
- v35 pilot dev: math expression results **11/16**, direct numeric answers **0/16**, reading exact **6/16**. The prior 20M 8k baseline was **11/16**, **0/16**, and **5/16**, respectively.
- v33 `dev2`: math correct proxy **5/12**, reading correct proxy **3/8**, matching the 20M baseline on those subsets.
- The 95M model produced valid structured tool output on **16/16** pilot math items, but some generations selected a distractor number or omitted an operation. Direct-answer prompts often copied a starting quantity rather than returning the computed value.
- The five temporarily parked tmpfs snapshot directories were restored and all **16** files were SHA-256 verified against their pre-run hashes.

## Follow-up configuration

The authorized follow-up resumed the 95M model and Adam state for **21,600 additional training seconds**. Its adjustment targeted the mismatch between structured/tool formatting and answer-only numeric output:

- For existing `zh_tool` / `math_tool` rows, train the evaluation-aligned `Give only the answer.` target with **45%** probability; retain structured and calculator-feedback formats for the remaining samples.
- Use the existing replay pools with weights `adv_zh=20`, `adv_en=20`, `zh_tool=18`, `math_tool=18`, `reading=20`, `gsm=15`, `chat=5`, and retain 2% v35 pilot sampling.
- Use AdamW learning rate **3e-6**, weight decay **0.01**, and resumed Adam moments.
- Evaluate only the same existing v35 pilot dev and v33 `dev2`. No full v38 suite or sealed/final data.

## Completed follow-up results

The follow-up completed **21,603.16 seconds** of training, reaching global step **62,781** after **10,316 cumulative updates** from the source step. Final model SHA-256: `41e8f36db1356b3f31dcf43b0c6f5d2b041024f7dc2f8f4583259be5de550ebc`; the matching AdamW checkpoint is preserved with the model and RNG state in the private Git archive at `model-artifacts/step-62781/`. The archive is split into verified parts below GitHub's per-file limit; no public release was created.

| Evaluation | Math | Reading |
| --- | --- | --- |
| v35 pilot dev | `goal_exact` **14/16**; `known_exact` **11/16**; `plan_exact` **14/16**; valid tool **16/16**; expression result correct **11/16**; answer-only direct numeric **0/16**; feedback correct **11/16** (feedback echo **16/16**) | exact **4/16** |
| v33 open `dev2` | correct proxy **5/12** | correct proxy **3/8** |

On the pilot math set, `goal_exact` rose from **10/16** after the initial 3h run to **14/16**, while expression-result correctness and answer-only numeric correctness were unchanged. On v33 `dev2`, math and reading were unchanged from the initial 3h run. Pilot reading exact was **4/16**, versus **6/16** after the initial 3h run. These are small diagnostic samples: the results suggest improvement in one structured-format metric, but do not establish broad improvement; direct numeric answering remains a failure mode.

## Artifacts and safety checks

- `run/large95m_6h_pilot_dev.json` and `run/large95m_6h_dev2.json` contain the detailed limited-evaluation outputs. Both identify the final checkpoint hash and step.
- `run/scale6h_done.json` records completion and the evaluation artifact hashes.
- The runner restored all five tmpfs snapshot directories; all **16/16** files matched the original SHA-256 manifest. `run/scale6h_tmpfs_checkpoint_parking.json` records the restoration manifest.
- The current step-62,781 model and full AdamW/RNG resume state are committed as size-limited, SHA-256-verified chunks under `model-artifacts/step-62781/` in the private Git repository. `CHECKPOINT_ARCHIVE.md` documents clean restoration and resume; the tracked `latest.json` is normalized to archive-relative paths and the restore script writes usable absolute paths.
- No sealed/final data was accessed, and the full v38 suite was not run.
