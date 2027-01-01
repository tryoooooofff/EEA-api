# M15.16.2.15 — partial investigation; training not started

**Final evidence status: `INSUFFICIENT EVIDENCE`**
**Single recommended direction: Improve bilingual conversational instruction data.**

This report is a partial result, not completion of the eight-hour mission. An actual 20M Language Student diagnostic and candidate-data preparation were performed. Neither Arm A nor Arm B was trained; there are no candidate checkpoints or independent SFT results. The reason for stopping was an unresolved data-quality gate, not CPU unavailability. Further curation may resolve the blocker; this report does not assert that doing so within eight hours is impossible. No extra steps, losses, QA scores, math scores, sealed results, optimizer states or trained weights are fabricated.

## Identity and safeguards

* Branch at start `arena/eb2fd297-eea`; starting commit `8388c67`. Worktree already included the previous web integration and unrelated untracked files; these were preserved. No PR was merged.
* Original 20M Language Student: 20,108,160 unique parameters; SHA-256 `8b0f2938b9217ba06ac9eff0db7d98700a7e028ef2e3cc262592419e84b658c8`. Separately copied to `.local/m15_16_2_15/checkpoint-backups/original.pt`, hash checked and strict-loaded. Original bytes were reassembled previously from EEA-sources commit `440d64e6c76a4497d225711fdcece018187be7ee`, verified tensor-identical to that recovered copy, not necessarily identical to an earlier Kaggle archive.
* CPU-adapted Student: SHA-256 `73548961dddf55e219d2967083197bfd6b9cab48a532220cd0f61b515fb5fd3b`. Independently copied, hash checked and strict-loaded. Contrary to the mission's stale remote assumption, this file was successfully pushed in main-repo branch commit `82d34b4` and cleanly re-downloaded/strict-loaded in the earlier 14C `REMOTE_RECOVERY_REPORT.md`. It is a Git blob, not a Release asset. The two new copies here are same-host ephemeral backups, **not** independent off-machine backups.
* Frozen tokenizer SHA-256 `0ab21315b665b0847197dd08c248d445795d3495bd7b4e1913cae7d646dfe013`; no architecture, tokenizer or old checkpoint was modified. The 95M foundation, its separate arithmetic derivative, and the failed 20M arithmetic Student were not loaded or trained.
* Existing 5,000-/3,000-step and CPU adaptation scripts/reports were inspected; `best_step=3000` is in the original metadata. A separately identifiable 5,000-step checkpoint was not found in the inspected locations. The 143,638-item old math SFT index exists, but its actual JSONL and shards are absent; it was not reused.

## Generation investigation and starting-checkpoint decision

Both models were strict-loaded on CPU with no missing/unexpected keys. All parameters and evaluated forward logits were finite. BOS=3, EOS=4 and PAD=0 matched the frozen tokenizer. There is no generation KV cache; `generate` recomputes the causal context, and stops on EOS. The diagnostic uses batch size one, so there is no padding attention-mask confound; **batched right-padding equivalence was not separately tested**. No change to inference settings was found to fix the behavior. Prompt: `User: ...\nAssistant:` or `用户：...\n助手：`; greedy decoding, no sampling, max 32 generated tokens.

Ten newly authored, explicitly **open exploratory/dev** prompts (5 per language) were processed for each model, raw outputs retained. They are not blind and were not formally scored for relevance or correctness. Fraction of repeated trigrams >=0.5: original 6/10, adapted 2/10. Empty decoded outputs: original 0/10, adapted 3/10. EOS within the cap: original 1/10, adapted 7/10. Both produced irrelevant or incoherent text, and the counts are far too small to show a general difference. See `BASELINE_DIAGNOSTIC.json` and `M15_16_2_15_RAW_PREDICTIONS.jsonl`.

Supplementary token-weighted LM NLL (only two newly authored texts per language/type; includes EOS):

| Category | Original | Adapted |
|---|---:|---:|
| English short | 6.1927 | 5.4063 |
| Chinese short | 7.0429 | 6.4023 |
| English paragraphs | 5.2130 | 5.2001 |
| Chinese paragraphs | 7.2852 | 7.3764 |

These tiny illustrative samples are not representative. Consistent with the old 14B caution about paragraph/generation regressions and the new early-empty outputs, the **original** is the provisional common starting checkpoint if a later proper two-arm experiment is authorized and passes quality gates. The adapted model was better on these two short-text NLL slices and had less repetition in the ten-prompt sample; the selection is conservative, not proof of superiority.

## Candidate data, limitations and stopping decision

A reproducible *candidate pool*, **not approved training data**, contains 20,471 rows / 1,713,489 prompt-plus-answer tokens. Breakdown: SQuAD 4,558; CMRC 5,952; GSM8K 6,543; BiToD request-clarification 3,390; 28 hand-authored items. English 1,073,697 tokens, Chinese 639,792. See machine-readable manifests for counts, hashes, licenses, source identity, rejections and reproducibility caveats. No candidate data were trained on.

Only 10 examples are genuine hand-authored general tasks, 14 are basic math, and 4 are clarification/logic, with much of the remainder from grounded QA, English GSM8K word problems, and narrow restaurant/hotel clarification. Five-row sampling uncovered stereotyped or unsupported statements in the initially selected Dolly mirror; the entire mirror was excluded. BiToD has some awkward or apparent booking-capability implications. CMRC excerpt cropping may drop context. Even checked arithmetic annotations do not prove semantic correctness. More curation, independent source attribution/licensing review and semantic-family deduplication are needed. Oversampling these small/narrow groups or presenting them as a 35% general-conversation mixture would misrepresent the dataset and risk degrading the model. There was no defensible balanced Arm A or math-emphasis Arm B to compare.

Old exposed 80 and Heldout140 questions were locally checked against original question text using exact and 5-gram thresholds, not publicized; this does not establish paraphrase-level or other historical non-overlap. Historical pretraining sources remain inaccessible. No new source/structure/range-independent dev and sealed benchmark was completed; target 300–400 evaluated cases was not met. The old diagnostic sets are not presented as blind tests. More detail and small human inspection counts are in `M15_16_2_15_DATA_QUALITY_REPORT.md`.

## Compute and validation

Two logical CPUs, Intel Xeon 2.60 GHz; reported RAM 3.8 GiB and approximately 7.2 GiB disk free at start; PyTorch CUDA unavailable. No GPU used. The paired diagnostic's internal timer is stored in its JSON; token throughput and peak RSS for training are not available because training did not occur. The sandbox wall date differed from the platform-provided date; wall-clock dates should not be treated as independently verified.

`test_prepare_data.py`: three model-free tests passed, including exact Fraction calculations, last-annotation matching, rejection of unsupported expressions, and normalization. Both checkpoint smoke loads and forward/generation diagnostics passed technically; output quality did not pass a capability gate. Source syntax compiled. No complete independent benchmark, SFT quality tests, or new checkpoint recovery test was performed.

## Persistence and recovery

Experiment source, small open diagnostics, checks and manifests were committed and pushed on the current branch at `a5424f84ff0e4832d30dd0f52e820f0627f4ab6b`; the earlier committed Studio changes were also pushed as its ancestors. The separate uncommitted web changes are not part of this experiment. A clean empty Git repository fetched that commit and recovered `prepare_data.py`; its SHA-256 matched the workspace and it compiled. This was source-only recovery, not a model/dataset recovery. The candidate source data and derived JSONL remain local under `.local`; no verified private permanent copy or remote clean download exists. Rebuilding it requires pinned external source files **and** local access to prior restricted exclusion data, whose private remote recovery remains unverified. The mission previously recorded GitHub Release asset upload failure; this investigation did not repeat that known blocked operation or publish sealed labels. No new trained binary exists to publish, and no result is called recoverable from a release merely because a manifest exists. No merge was attempted.
