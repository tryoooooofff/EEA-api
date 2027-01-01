# Audit of preceding CPU adaptation

## Scope and identity

Audited the actual previous `mini_language_distill/cpu_local_pilot/run_cpu.py`, `run_20261213T183806657469Z/summary.json`, and both model manifests in this directory. The input was the 20M **language** Student from EEA-sources commit `440d64e6c76a4497d225711fdcece018187be7ee`, not the arithmetic Student. The selected checkpoint metadata records `stage=cpu_pilot`, `arm=ce_lr_5e-5`, `step=100`; the learning rate itself is reconstructed from the prior script and report, not independently embedded in the checkpoint. There is no signed training attestation.

## Data, partition and preprocessing

The single training source was `m15_16_2_1/data/foundation_train_prose.jsonl` (18,618 text records; repository source manifest identifies Universal Dependencies materials). The script normalized whitespace, removed exact duplicate normalized strings globally, tokenized with `m15_16_2_12/tokenizer/nla_bilingual_spm32k.model`, and retained examples with 5–63 tokens. It stratified English and Chinese and used Python `random.Random(20270102)` and `random.Random(20270103)` respectively to shuffle each eligible list. In each language the first 64 were development, the next 64 were test, and the rest formed training pools: 12,757 English and 4,961 Chinese.

Reconstructing the script's actual partitions produced 17,718 train texts, 128 dev and 128 test; all three pairwise intersections were **zero under the script's exact whitespace-normalized string criterion**. The checks do not exclude near-duplicates or sentences from the same source document. Each arm used an identically seeded sampling stream: 800 sentence draws (782 unique texts) across 100 steps, 4 sentences per microbatch and 2 accumulation steps, with two English and two Chinese examples per microbatch.

Each sequence was `[BOS] + SentencePiece(text) + [EOS]`, shifted for next-token CE, right-padded to 64 inputs, labels of padded positions set to -100; no explicit attention mask, which does not let right-padding influence earlier positions under causal attention. Optimizer was AdamW, weight decay 0.01, gradient norm clip 1.0, constant LR (`2e-5` or `5e-5`), no scheduler, CPU FP32. Evaluation occurred at steps 50 and 100 for each arm, plus the baseline, using the same 128 dev sentences. Selection compared macro-average of English and Chinese token NLL, including the baseline. The selected weights-only checkpoint was `ce_lr_5e-5` step 100; optimizer state was not stored.

The prior 128-sentence dev set was **used repeatedly for selection**. The prior separate 128-sentence test was evaluated for baseline and the selected model and its outcomes were reported; it is **previously exposed**, not a new blind test. Their overlap with earlier Kaggle training, original pretraining, and previous experiments is unknown. The original 103-shard 1.016B-token Kaggle package is unavailable locally.
