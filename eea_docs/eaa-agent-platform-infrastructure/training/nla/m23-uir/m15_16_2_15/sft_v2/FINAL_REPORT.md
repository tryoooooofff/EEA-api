# M15.16.2.15 — bilingual 20M SFT research, iterations A–G

**Research verdict: `INSUFFICIENT EVIDENCE`. Repository completion: `PARTIAL`.**
The experiments ran, but neither general instruction-following nor robust mathematics
was recovered. No model is promoted. The only recommended next direction is **improve
bilingual conversational instruction data**, with independent quality review and a
truly source/structure-separated evaluation. Do not interpret a falling CE loss,
a short output, a particular checkpoint, or the small raw scores as a capability pass.

## What was done

The original 20,108,160-parameter **Language Student** (SHA-256
`8b0f2938b9217ba06ac9eff0db7d98700a7e028ef2e3cc262592419e84b658c8`)
was the common starting point. The frozen tokenizer SHA-256 is
`0ab21315b665b0847197dd08c248d445795d3495bd7b4e1913cae7d646dfe013`.
No 95M model or separate arithmetic Student was used. Architecture and tokenizer
were unchanged. All arms used CPU, two threads, ordinary CE, bilingual User/Assistant
templates, prompt/padding masks and supervised EOS, AdamW 3e-5, constant LR,
batch 4, microbatch 2, sequence limit 128, and clip 1.0. There was no RL, KD or
output-time arithmetic repair. Tests cover both language masks and EOS.

The 38,451-row / 2,769,138-token base training pool is mostly Math23K (21,342),
SQuAD (4,554), GSM8K (6,543), and CMRC (5,934), with only 78 surviving authored
instructions. Supplementary sets: 236 authored basic-math questions; 2,205 licensed
NI translation/lexical-overlap items; 11,016 rule-generated instruction items;
12,000 rule-generated arithmetic items. The alternative explanation pool has 29,722
rows and retains the **last verified calculation**, not a full solution. Pools overlap:
these counts must not be summed as unique examples. The two new synthetic sets have
limited vocabulary and templates; an independent parsing audit verified 11,016/11,016
and 12,000/12,000 labels and token lengths, but this is not human evaluation of natural
conversational diversity. 24 representative instruction-family examples were inspected.
Translations are restaurant-domain or a tiny color vocabulary; lexical overlap does not
verify underlying facts. Existing-source provenance, exact counts, checksums, known
license/attribution uncertainties and filters are in the manifests. In particular,
Math23K repository licensing does not by itself establish all original-text rights;
SQuAD text and CMRC have additional attribution/share-alike considerations. The private
archive is research-only until rights are independently reviewed.

We checked normalized exact/character-5-gram near-duplicates against the prior exposed
80, Heldout140 and new development/sealed questions; no old labels were published.
This does not guarantee semantic, numeric, template, source or historical-pretraining
independence. QA context cropping can remove necessary information; checked math
expressions do not prove a word problem's semantic correctness. Dolly, BiToD and KdConv
were not used because of quality, capability-claim, coverage or provenance concerns.

## Design and development selection

A balanced and B math-emphasis each ran 300 steps from the same weights. Their
schedules are length-paired and have exactly 83,543 non-padding input tokens per arm;
this is the main matched-budget comparison. A/B differ in actual composition, not just
a nominal label. C added small basic math, D short verified calculations, E licensed
translation/overlap tasks, F the expanded synthetic instruction set, and G expanded
arithmetic plus instruction tasks. C–G have different budgets and mixtures and are not
controlled equal-compute comparisons. Training details and source hashes are in the
saved configurations and logs.

Development set: 140 items (80 math, 40 grounded QA, 20 general; 70 per language).
Greedy generation uses max 32 new tokens. Numeric answers require a direct number or a
terminal explicit Answer/答案 marker; no repair is applied. QA uses exact normalized
answer matching; general examples can use normalized substring matching and may be false
positives. The rule frozen before the final evaluation selects the best macro average of
math, QA and general within each arm, earliest step on ties. `selection_manifest.json`
records hashes and the rule. F was the best F/G exploratory preservation choice on
**dev only**; it is not a global promotion. Eight fixed models were evaluated after
selection, so these are multiple exploratory comparisons, not a confirmatory test.

| Frozen model | step | dev math /80 | dev QA /40 | dev general /20 | dev total /140 |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 0 | 0 |
| A balanced | 300 | 0 | 2 | 1 | 3 |
| B math-emphasis | 150 | 0 | 0 | 1 | 1 |
| C basic math | 500 | 0 | 0 | 1 | 1 |
| D short steps | 900 | 0 | 2 | 1 | 3 |
| E translation/overlap | 750 | 0 | 2 | 0 | 2 |
| F synthetic instructions | 1000 | 5 | 1 | 0 | 6 |
| G synthetic arithmetic | 1500 | 1 | 2 | 0 | 3 |

F's five dev math successes were **all 10-percent-of-round-number questions** (two
English, three Chinese); no general arithmetic ability follows. A300 vs B300 is the
paired 300-step comparison: A math/QA/general 0/80, 2/40, 1/20; B 0/80, 1/40, 0/20.
The dev-selected B150 is used in the subsequent frozen-model evaluation; it is not an
equal-step comparison against A300. D generated at least one plausible-looking but
incorrect step (for example `64/2 = 10`); it does not demonstrate reasoning recovery.

## Once-only held-out evaluation and post-hoc diagnostics

The original sealed set has 120 items (80 math, 40 QA; 60 per language). It was not
used in model/checkpoint selection. It and its labels, seeds and predictions are not
committed. Its math questions share wording templates and operation structures with dev,
although the generated numerical ranges and seeds differ; training datasets may still
contain overlapping numbers and structures. It is **not** a clean structural or source
holdout. Additionally, an 80-item post-hoc authored diagnostic covers eight families,
5 examples per language/family; it was created after observing A–E, before F/G, and
protected from subsequent F/G training by exact/5-gram filtering. It is not
pre-registered, may share semantic structures with original source data/pretraining,
and each family has only ten total examples. These two sets plus dev total 340 rows,
but the post-hoc set does **not** retroactively satisfy a 300–400 fully independent,
pre-registered dev/sealed benchmark requirement.

| Frozen model | sealed math /80 | sealed QA /40 | sealed total /120 | post-hoc structures /80 | low-range math /40 | instruction heuristic /40 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 0 | 0 | 0 |
| A | 0 | 0 | 0 | 2 | 3 | 1 |
| B | 0 | 0 | 0 | 1 | 0 | 0 |
| C | 0 | 0 | 0 | 6 | 2 | 0 |
| D | 0 | 1 | 1 | 4 | 1 | 1 |
| E | 0 | 0 | 0 | 2 | 0 | 2 |
| F | 1 | 1 | 2 | 1 | 2 | 2 |
| G | 0 | 0 | 0 | 3 | 0 | 3 |

Both 40-item diagnostics are post-hoc and non-blind; instruction and basic-number
structures can overlap training. On sealed, F's two correct were Chinese (one math,
one QA); English 0/60, Chinese 2/60. Original and A were 0/60 in both languages.
F's sealed numeric format was parseable on all 80 questions, but only 1/80 was correct:
**valid format is not correctness**. On sealed, EOS counts were original 3/120,
A 117/120, F 119/120; high trigram repetition (>=0.5) was original 62/120,
A 3/120, F 1/120. Improved termination/repetition is not instruction quality.
The raw instruction numbers in the table are loose substring heuristics. Manual review
of **all** heuristic-positive open instruction outputs found A 1, B 0, C 0, D 1,
E 1, F 1, G 1 semantically acceptable; for example G mentioned the target fruit while
not selecting it and returned a color word when asked for one character. No sealed
questions/answers are quoted. Aggregate counts by language/task, numeric invalidity,
empty, repetition and EOS are in `final_aggregate.json`. Open dev and post-hoc
instruction/low-range predictions are archived in `open_predictions.tar.gz`; sealed
and structural-private predictions are excluded. Individual structural-family
counts are very small and must not be interpreted as reliable generalization.

## Resource use and checks

Hardware was 2 logical Xeon CPU threads, about 3.8 GiB RAM, no CUDA. Monotonic
training-plus-dev durations and process peak RSS: A/B combined 387.4 s / 1,412,872 KiB;
C 498.1 s / 1,383,496 KiB; D 600.6 s / 1,379,396 KiB; E 506.1 s / 1,411,000 KiB;
F 1,228.5 s / 1,393,584 KiB; G 934.3 s / 1,424,804 KiB. F includes CPU contention,
so these are wall times, not comparable throughput benchmarks. F ran 2,000 steps,
384,937 meaningful input and 40,401 supervised tokens, 6,194 distinct sampled rows;
G ran 2,000 steps, 327,114 input and 32,575 supervised tokens, 6,965 distinct rows.
Other actual mixture/token counts and loss/gradient logs are in the private archive.
Final evaluation took 253.7 s. The sandbox clock and platform date disagreed; monotonic
durations rather than wall dates are used. No paid external compute was used.

Six unit tests passed, including English/Chinese masking and EOS and guarded numeric
parsing; both full synthetic-data audits passed. Model tensors were finite and strict
loads passed. Replaying B150, C500, D900, E750 and F1000 from the original checkpoint
reproduced the selected weights bit-for-bit before saving their optimizer states;
there was no separately saved original intermediate optimizer to compare bit-for-bit.
Constant LR has no scheduler state. C/D/E replay artifacts and all other unselected
checkpoints remain local, not verified remotely; G's selected optimizer was not
replayed. A300 original and B150/F1000 replayed optimizer states are preserved below.

## Persistence and verified recovery

Private Git branch `arena/eb2fd297-eea`, commit
`fc5534b3dbc29652d25f65fd8b0f1cc11f4076f2`, contains split A300, B150 and F1000
weights and optimizer states, the six derived data files and open training summaries.
It is **private Git storage, not a GitHub Release**; GitHub warned that the 75 MiB
chunks exceed its recommended 50 MiB size. The private repository's visibility must
not be made public without data-rights review. Other selected/unselected weights and
restricted benchmark data are not included. An older Release-upload attempt had
already failed, and was not repeated. The archive is not a substitute for an authorized
restricted off-machine copy of the sealed benchmark: that remains unverified and is a
reason for `PARTIAL`.

From a fresh blobless clone of that exact remote commit, each part and reconstructed
checkpoint/optimizer SHA and size matched `model-artifacts-v2/artifact_manifest.json`;
all six data files were extracted by streaming and their hashes and row counts matched.
Five necessary model/tokenizer/inference source files were separately fetched from the
same clean clone and hash-verified. Each remote-recovered A, B and F checkpoint strict
loaded as 20,108,160 parameters with finite weights, deterministic greedy generation,
and its corresponding optimizer loaded and completed a finite CPU training-step smoke
test, using the clean source and existing sandbox PyTorch/SentencePiece dependencies.
For the harmless instruction “Return the number 4”, F generated “A”; technical recovery
was successful but this is not semantic success. Full non-secret hashes and clean
smoke outputs: `remote_recovery.json`; source/reconstruction tools are in this folder.
No merge, force push or historical checkpoint replacement occurred; unrelated worktree
changes were left untouched.
