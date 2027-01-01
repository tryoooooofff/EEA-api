# M15.16.2.14B — 20M language Student independent evaluation & retention pilot

## Decision and scope

**Partial / inconclusive for retention; not ready to allocate GPU.** The CPU-adapted checkpoint improves token NLL on these language samples, but its generated answers are poor and the math exact-match metric is at a floor. This is not proof of math preservation. The required independent off-machine persistence and recovery of the adapted checkpoint also failed. No CE/KD/SFT, GPU, 95M reconstruction, PR merge or checkpoint overwrite occurred during this evaluation mission.

## Checkpoint identity and provenance

Both are the same 20,108,160-unique-parameter language architecture and frozen tokenizer, independently loaded with strict key matching; all tensors/forward values were finite and repeated forward was bitwise equal on CPU. All 56 state tensors differ between the checkpoints. This is **not** the earlier failed arithmetic-distillation Student.

| Artifact | SHA-256 |
|---|---|
| Working original `.pt` reassembled from GitHub source | `8b0f2938b9217ba06ac9eff0db7d98700a7e028ef2e3cc262592419e84b658c8` |
| CPU-adapted `selected_cpu_student.pt` | `73548961dddf55e219d2967083197bfd6b9cab48a532220cd0f61b515fb5fd3b` |
| tokenizer model | `0ab21315b665b0847197dd08c248d445795d3495bd7b4e1913cae7d646dfe013` |
| model implementation | `a992a840e3c5e3747ebe00865a00a41f64880bb514bd891fd1d5966c2864a4b5` |

The original was independently cloned from `EEA-sources` commit `440d64e6c76a4497d225711fdcece018187be7ee` and reassembled in a clean directory. Archive hash differs because of repacking, but all tensors and config match the working original exactly; strict loading and inference succeeded. This does not establish the SHA of the initial Kaggle archive. Adapted exists and was locally copied, strict-loaded and inferred with matching hash, **but was not recovered from remote storage**. Its exact identity and metadata are in `adapted_checkpoint_manifest.json`; retain the local file until an authorized durable backup is confirmed.

## Audited prior CPU pilot

The selected model was `ce_lr_5e-5`, step 100, selected by repeatedly querying the same dev set over two learning rates and two checkpoints. Previous train/dev/test normalized exact intersections were zero, but dev is **selection-exposed**, the old test is already exposed, and prior pretraining/Kaggle source overlap is unknown. AdamW, weight decay 0.01, gradient clipping 1, constant LR/no scheduler, batch 4 × accumulation 2, two CPU threads; see `PREVIOUS_CPU_EXPERIMENT_AUDIT.md` for identity and split caveats. None of this is a new training run.

## New language NLL

All original/adapted evaluations use the same frozen SentencePiece tokenizer, BOS/EOS policy, 128-token context, per-token autoregressive cross entropy, with right padding masked from the loss. The main authored evaluation has 256 sentences/passages: 128 English and 128 Chinese, from only 32 bilingual scenario clusters; category examples share templates. Lower is better. Bootstrap resamples 32 clusters, 2,000 iterations; Δ = adapted − original.

| Group | Original NLL / PPL | Adapted NLL / PPL | Paired Δ NLL; 95% cluster CI |
|---|---:|---:|---:|
| All | 5.9063 / 367.34 | 5.8013 / 330.72 | −0.1050 [−0.1217, −0.0869] |
| English | 5.0589 / 157.42 | 4.9923 / 147.28 | −0.0666 [−0.0887, −0.0449] |
| Chinese | 6.8077 / 904.76 | 6.6618 / 781.93 | −0.1459 [−0.1704, −0.1208] |

Overall NLL fell 1.78% and PPL 9.97% on these examples; 157 of 256 per-example NLLs improved and 99 worsened. Category analyses are exploratory and uncorrected for multiplicity: paragraph NLL increased in both English (+0.1542) and Chinese (+0.1170); paragraph rows share a repeated suffix and cannot support a broad claim about all paragraphs. See `M15_16_2_14B_LANGUAGE_EVALUATION.json` for distributions and category values.

A **post-hoc** external sentence diagnostic (128 English UD EWT + 128 Chinese UD GSD) found NLL 6.7651 → 6.1807, Δ −0.5844 [−0.6246, −0.5464]; English 5.6588 → 4.9971; Chinese 7.3505 → 6.8071. English samples were chosen from different identified documents, but Chinese document clusters are not known; confidence intervals may be too narrow. Public test data, common treebank families and unknown pretraining contamination prevent treating this as a confirmed fully independent unseen test. Details, dataset commits, licenses and filtering are in `M15_16_2_14B_DATA_PROVENANCE.md`.

Recent accessible CPU data (18,618 rows) showed no exact or character 5-gram Jaccard ≥0.8 match to the authored examples; that filter cannot detect paraphrases or unavailable historical data. The externally sourced rows were filtered similarly. The authored examples, sealed answers and model outputs have already been processed here, so they should not be reused as a future genuinely fresh test.

## Mathematical retention and generation

80 bilingual problems (20 each basic, larger-range, natural language and multi-step), checked by a separately written exact arithmetic program: 80/80 stored answers agreed. Both checkers were authored in this mission and no independent human semantic audit was performed. Same prompt, greedy decoding, BOS/EOS and 24-token cap were applied to both models. Strict numeric-only parser rejects explanatory text and units; no external solver fixes model outputs. Exact and numerical equivalence: **0/80 → 0/80**; every category and language also 0. Invalid parsed outputs 78 → 65; repeated trigram fraction ≥0.5, 32 → 34. A nominal independent-item Wilson 95% upper bound is 4.58% for 0/80, but related templates violate its independence assumption. Zero-to-zero cannot establish preservation or forgetting.

Two additional *post-hoc* floor diagnostics do not count as generated-answer accuracy:

- Gold answer plus EOS teacher-forced NLL 3.7206 → 3.5377; family-cluster bootstrap Δ [−0.2622, −0.1000]. This apparent gain is dominated by EOS: **answer-only** NLL 3.3243 → 3.3469, Δ +0.0225 [−0.0881, +0.1295], while mean EOS NLL falls 5.2807 → 4.2890. Chinese answer-only NLL worsened 4.1120 → 4.2985 (exploratory family-bootstrap Δ CI [+0.0816, +0.2994]); English 2.5416 → 2.4012, CI crosses zero. Category intervals rely on only four template families and multiplicity is uncorrected.
- Pairwise teacher-forced ranking of the gold numeric string against a single distractor equal to gold + 1 is 47/80 → 46/80, original-only 7 and adapted-only 6; 79/80 pairs have equal tokenizer length. This artificial, post-hoc binary ranking is not generation, can exploit surface biases, and cannot prove either model can solve the task or that ability was retained.

The 16 fixed generation prompts showed structural invalid 6 → 9, repetition threshold 6 → 9, early EOS (<3 tokens) 0 → 1, any EOS 1 → 6, empty 0 → 0, median latency 0.190 → 0.188 seconds on the two-thread machine. One blinded reviewer marked unrelated outputs 7 → 9 (unclear 4 → 3), a subjective exploratory label. Structural-invalid discordance: one improvement, four regressions, exact McNemar p=0.375; small sample, no multiple-testing adjustment. NLL improvement does **not** establish improved instruction following, factuality or useful interactive generation. Full aggregate diagnostics and definitions are in the corresponding JSON; raw text is deliberately local under ignored `sealed/`.

## Reproducibility, security and persistence

Main evaluator: 47.03 seconds and 546.81 MiB peak process RSS; excludes later diagnostics. Full NLL repeated after reload with max absolute difference 0; four greedy sequences per model reproduced. Unit tests 5/5 passed. The public files are code and aggregate metrics; questions, answers, predictions and blinded labels are locally excluded by `.gitignore`. There is **no authorized private remote backup** of those local sealed files and they will not survive loss of the workspace. Checkpoint adapted weights do not contain sealed labels, but are not durably published either.

A versioned adapted checkpoint was committed locally in the `EEA-sources` clone (`2730b0febe10c7203aba3baa2ecb31885a067d04`) but the non-force push returned HTTP 403. A separate main-repository versioned GitHub Release creation attempt failed uploading to `uploads.github.com` with EOF; API lookup confirmed no release. The adapted file therefore has no verified remote version, no clean remote download, and no off-machine recovery. Original recovery is successful but does not repair this missing requirement; see `CLEAN_RECOVERY_REPORT.md`.

## Recommended single next direction

**First secure and independently recover the adapted checkpoint**, and preserve the sealed evaluation material in authorized private storage; then design a fresh, genuinely independent and sufficiently sensitive language/math/generation assessment before any GPU training decision. This is a recommendation, not an executed next experiment. The exact user-provided status/direction option wording is not present in the available session context; the operational conclusion is partial/inconclusive and checkpoint persistence first, without claiming one of the unavailable labels verbatim.
