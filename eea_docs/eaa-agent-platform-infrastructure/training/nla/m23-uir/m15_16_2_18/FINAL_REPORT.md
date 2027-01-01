# M15.16.2.18 — 20M Language Student continuation

**Repository status: PARTIAL — experiment completed and checkpoint preserved; quality and benchmark readiness remain insufficient.** The user explicitly authorized training and reported already having a key copy; that statement is not an independent recovery test. Earlier no-training instructions for M15.16.2.17 were superseded for this new run. No sealed material was read for training, evaluation or selection.

## What ran

- Continued the previously selected historical F1000 **20M Language Student** checkpoint and its replay-verified AdamW optimizer, not the separate 20M arithmetic Student or either 95M model. Architecture/tokenizer unchanged, parent hashes and run plan in `RUN_PLAN.md` and `artifact_manifest.json`.
- CPU only, 2 threads, fixed one-pass schedule: 52 unique examples, 13 updates, 2,214 total input tokens and 395 supervised answer/EOS tokens. Parent optimizer global step 1000 advanced to 1013. Runtime 6.94 s, reported peak RSS 1,066,196 KiB. All reported losses and clipped-gradient norms were finite.
- The 52 are the existing agent-reviewed pilot: 40 agent-authored and 12 prior-used GSM8K human-source math examples. There was **no independent human review** and no quarantined dataset was used. This data is neither balanced natural dialogue nor sufficient to meet the foundation target.

## Development-only comparison

| Metric, previously open 32-item dev | Parent F1000 | Continued F1013 |
|---|---:|---:|
| Math exact | 0/16 | 0/16 |
| General reference exact | 0/16 | 0/16 |
| General nonmatches requiring semantic review | 16 | 16 |
| Empty outputs | 0/32 | 0/32 |
| Trigram repetition flag | 0/32 | 1/32 |

The agent inspected all 16 general outputs for both models; many remained off-topic, incoherent or repetitive. The exact-match results do not establish general semantic accuracy, and the dev is small, previously exposed and not independently human reviewed. No evidence of an instruction-following improvement or generalization; this is an experimental artifact, **not selected, deployed, or production-ready**. See `dev_comparison.json` and `dev_predictions.jsonl`.

Historical open-text NLL (2 short and 2 paragraph texts per language) changed as follows: EN short 6.2122→6.2151; ZH short 7.4385→7.2864; EN paragraph 5.2961→5.2854; ZH paragraph 7.5195→7.3962. Lower NLL is better, but these tiny exposed probes cannot establish retention or broad language quality. See detailed token counts in `dev_comparison.json`.

## Persistence and recovery

New checkpoint and its optimizer state are stored in private Git; optimizer is four ordered chunks, not a modified historical optimizer. Five asset files total 241,369,422 bytes; precise sizes/SHA-256 and source identities are in `artifact_manifest.json` and `SHA256SUMS`. Checkpoint SHA `18b742913aef9127639be3f739b9362cb3aee5e5fdc27679ffb7517d774ff363`; reassembled optimizer SHA `6295be75ac704a4eaf8fc26e0ab16b7c8c284ef06e0bec53c04617718a57d7d4`. No GitHub Release was created; authorized private Git is used as in the previous workflow. A fresh same-machine remote clone at `bebe88f8b44b80359daaaae62bf47e8740601d0b` verified all five files, reassembled and loaded the optimizer, reloaded the exact tokenizer and 52-row source schema, strictly loaded the model and ran deterministic bilingual CPU inference; see `CLEAN_RECOVERY_REPORT.md`. Recovery tests do not imply a second physical device or independent secure key custody.

## Next work

Collect and independently review substantially more natural Chinese/English instruction data and a genuinely independent benchmark before using this small continuation to support any broader conclusion. The model remains experimental; no defaults were changed.

Git: current branch `arena/eb2fd297-eea`, starting commit `ff8a23f32748acc41d3084e6710c83524e89a74c`; source plan committed at `a16672e`, asset commit `e2036b4`. No PR was opened or merged; unrelated pre-existing work was not committed. The repository filesystem was nearly full (~94 MiB free after preservation); no historical data was removed.
