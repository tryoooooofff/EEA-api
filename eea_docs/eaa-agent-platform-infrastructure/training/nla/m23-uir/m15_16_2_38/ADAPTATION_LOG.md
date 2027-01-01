# v38 adaptation and execution log

## Evidence that triggered the prompt-position intervention

The first complete checkpoint trace (D44465, all 128 questions, both prompts, 256-token generation cap) showed zero primary-correct outputs in both conditions. On controlled-reading items, the target-focused instruction was appended after the question. At the first generated token, mean attention mass to that appended hint was 0.709 at layer 0, 0.857 at layer 2, and 0.789 at layer 5; the same token's mean mass to the story/context was 0.138, 0.060, and 0.097. This is descriptive attention, not proof that the hint causes failure.

## Adaptive change and validation

Before running the strategy test, `evidence_first` was changed to put short target-disambiguation guidance **before** the complete, unchanged source question/context. This keeps the actual question—especially first/later/negation wording—at the latest prompt positions. The test uses all 32 controlled-reading questions and all 16 bilingual pairs, separately for all three checkpoints. Existing plain and target-focused runs remain the full-suite baseline; no rows or context were dropped.

The intervention changed the attention map but not answer quality. On the 32-question controlled subset, first-token hint mass fell from about 0.71–0.80 at layer 0 and 0.85–0.86 at layer 2 under target-focused to about 0.31 at layer 0 and 0.20–0.22 at layer 2 under evidence-first. Yet evidence-first returned 0/32 exact answers for D44465, B50465, and E50465. Both questions in a pair preferred their own reference answer in 0/16 pairs for D/E and 1/16 for B; mean own-vs-foil summed log-probability margins were `+0.012`, `-0.075`, and `-0.068`, respectively. The attention redistribution therefore did not translate into a correctness or robust target-selection gain.

## Full-suite and controlled-pair outcomes

All three pinned checkpoints finished the frozen 128-question suite under both plain and target-focused prompting: 128/128 generated and scored per condition, 768 condition-question records total. The maximum new-token cap was 256; every full prompt remained intact and within the 2048-token context. Primary exact correctness was 0/128 for all six model/condition cells. Natural math had 0/48 strict numeric (and 0/48 currency-tolerant) correct per cell; natural reading had 0/48 exact and mean token F1 around 0.016–0.032; controlled reading had 0/32 exact in every cell.

Gold-answer mean log-probability per token shows a limited contrast: target-focused improved the natural-math score for all three models (e.g. D44465 `-4.897` to `-4.399`) but worsened natural-reading and controlled-reading likelihood, and never yielded an exact answer. In the 16 controlled pairs, the maximum own-answer preference was 17/32 individual questions and 1/16 both-own pairs (E50465 plain); every target-focused run had 0/16 both-own pairs. These are sequence-likelihood preferences, not calibrated probabilities of understanding.

Per-token-mean answer likelihood was also checked as a length-normalized sensitivity measure: own-answer preference remained near half (15–16/32 plain, 15–16/32 target-focused, and 16–17/32 evidence-first); no baseline prompt yielded a both-own pair, and only B50465 evidence-first yielded one (1/16). The weak target distinction is therefore not solely an artifact of summing variable-length answer probabilities.

For E50465, the generated-token mean Engram-to-base-embedding RMS ratio was `0.0539` (plain), `0.0505` (target-focused), and `0.0564` (evidence-first); corresponding mean cosines were near zero (`-0.0006`, `-0.0030`, `-0.0063`). These scalar activation summaries are descriptive only and do not establish Engram efficacy or causal use.

Bidirectional readout patching completed all 16 pairs, both prompt modes, both directions, and all six block-output layers for each checkpoint (192 direction-layer cases per model/mode). The intervention replaced a single layer's block output at the final prompt token and measured the two candidate answers' summed log-probability margin. Layer-wise paired effects and intervals are in `ANALYSIS.md`; interpret them locally, especially where the baseline pair margin is small. A summary-key mismatch was caught after D44465's 16/16 raw pairs had been written; the summary was regenerated from that complete file and validated without rerunning any inference.

## Qualitative check and stopping decision

The floor result is not just a narrow exact-match/parser artifact: for example, on `gsm-4479` the reference is 357 but sampled generations repeatedly use 12 as the answer; on the `overworld` reading item the model emits malformed/repeated “dunches” text; controlled-reading generations include unrelated Chinese tokens and repetition. `verify_runs.py` recomputes scores from saved decoded output and confirms token decoding, label-overlay application, prompt budgets, and trace-array integrity.

The predeclared decision rule was to stop prompt-only iteration if target preference and gold-answer quality remained weak after evidence-first. That condition was met: full-suite accuracy stayed at zero, controlled own-vs-foil preference stayed near chance, and evidence-first changed attention allocation without changing exact correctness. Do not infer that attention caused the original errors. The next useful direction is an input/template/answerability and training-data audit or a model-capability intervention, not another prompt-placement variant on this same evidence.

## Integrity and scope

- The frozen v37 suite hash is `e80d6c6ad6a16992756e9073dea6a791012509504656c2379a4e9d895e281c33`; it was not edited.
- The one manually verified Chinese label correction (`pair-0-zh-0`: frozen `共享文件夹`, effective `本地文件夹`) is applied through the explicit review overlay and retained in output metadata.
- `verify_runs.py` passed row order/hash, token decode, output score, prompt-budget, attention-mass, patch-direction, evidence-first, and trace-shape checks for all checkpoints.
- No prompt/context was truncated; no question was subsampled; no sealed/final data was read or rerun; no Studio changes, training, weight updates, or model publication occurred.
- Full per-question JSONL and compressed traces stay under `run/` as generated, untracked artifacts. `ANALYSIS.md` is the human-readable summary; `analysis.json` and `run/verification.json` preserve structured statistics and audit checks.
