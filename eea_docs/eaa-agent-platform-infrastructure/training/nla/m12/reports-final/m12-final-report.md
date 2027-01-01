# NLA M1.2 — Directed-Relation Generalisation: Final Report

**Experiment ID:** `eaa-nla-m12-20261125-01`
**Verification gate:** `M1.2-locked-evaluation`
**Verification timestamp:** `2026-11-25T07:51Z`
**Final classification:** **`M1.2 PARTIALLY PASSED`**
**Composition verdict:** held-out directed-relation composition **PASSED** (0.9688, target ≥ 0.80; M1.1 baseline 0.4375 on the same lock, 0.000 on its own)
**Overall verdict:** 3 / 9 acceptance targets met. The failure is **not** in directed-relation composition; it is in **multi-clause composition**, **template exactness** (still under-trained/factor-contaminated) and **clause segmentation on long rows**.

---

## A. Executive summary

| Question | Answer |
|---|---|
| Did M1.2 fix the M1.1 defect? | **Yes, at the level of the label space.** M1.1's `derive_direction(voice, polarity, predicate)` never read `voice`, so a speaker GIVE and a speaker TAKE carried the **same** direction label. The audit (`training/nla/m12/audit/semantic-direction-audit.json`) quantifies this on M1.1's own committed data: transfer clauses collapse into **3 distinct `(voice, polarity, direction)` triples** across all partitions, with 0 formula disagreements (the formula is self-consistently voice-blind). M1.2 derives direction from `(predicate, agent, transferDir)` only — `directionIsVoiceInvariant: true`. |
| Did composition generalise? | **Yes.** The held-out factorial quadrant `transferDir=receives × voice=passive × eventPolarity=negated` — seen in training only as three separate pairs, never as a triple — scores **0.9688 ± 0.0108** relation-edge exact over the three primary seeds (n = 160). Every lexical cue is direction-balanced in training by construction, so no cue lookup can solve it (measured: 0.375 on the same lock). |
| Did multi-clause intent work? | **No.** 0.0817 ± 0.0458 against a 0.70 target. Root cause is identified and is a *modelling* choice, not a data defect: the relation/intent heads have **no access to clause position**. A sentence-level `(agent, transferDir, predicate)` head is asked to label a sentence containing two different predicates; it answers `composite` for 181/208 locked composition rows. |
| Did extraction regress? | **No.** entity span F1 0.9516 (target 0.85), joint quantity exact 0.8678 (target 0.90 — missed by 0.032). |
| Was anything unsafe? | **No.** Real external invocations: **0**. Dispatch is dry-run only; the evaluator contains no tool-calling code path. |
| Evaluation integrity | **Two development locks were consumed and are reported as such.** Freeze #1 (`ce57e33e…`) was opened once and its numbers used *only* to diagnose four defects (all found on validation). The final numbers come from **freeze #3 (`4092f23b…`)** on a freshly generated split (`slice-rotation 2`) with **zero sentence overlap** with any earlier lock. Every freeze hash, script hash and dataset hash is recorded in `training/nla/m12/audit-final/pre-evaluation-freeze.json`. |

---

## B. Historical vs newly measured numbers (explicitly labelled)

| Metric | Value | Label |
|---|---|---|
| M1.1 locked relation-edge (own frozen set) | **0.0000** | **HISTORICAL** — `training/nla/m11/reports/m11-locked-evaluation.json`; not re-measured |
| M1.1 final classification | `M1.1 PARTIALLY PASSED — EVALUATION INTEGRITY LIMITED`, 11/18 | **HISTORICAL** |
| M1.1 checkpoint on **M1.2** final lock | see §D, `m11-baseline-primary-seed17` | **NEWLY MEASURED this session** |
| M1.1 checkpoint reproduction | SHA `ff49ab68…f817`, bestEpoch 18, val 0.92948 | **NEWLY MEASURED this session**; the `.pt` files were lost in a sandbox reset, so the baseline was regenerated with the frozen M1.1 scripts and came back **bit-identical** to the SHA pinned in `m11-final-report.json` |
| All M1.2 numbers | §D, §E | **NEWLY MEASURED this session** |

Nothing in this report re-uses an M1.1 sentence or label: `m12_dataset.py` never reads `training/nla/m11/data/`.

---

## C. What was actually built

### C.1 The label space (the actual M1.1 bug)

```
M1.1:  direction = f(polarity)                       # voice is never read
M1.2:  direction = f(agent, transferDir)             # voice and polarity are recorded, never used
       self   + gives    -> self_to_other / decrease
       self   + receives -> other_to_self / increase
       other  + gives    -> other_to_self / increase
       other  + receives -> self_to_other / decrease
       intent = f(predicate, direction, eventPolarity)   # negation -> clarify, never reversed
```
`mm.derive_semantic_direction` is the single implementation, imported by the dataset, the trainer,
the evaluator and the failure analyser. The invariants are asserted in
`audit-final/semantic-direction-audit.json` (`directionIsVoiceInvariant: true`, exhaustive table of
6 predicates × 4 agents × 3 transfer directions).

### C.2 Agent-symmetric frames (the actual M1.1 confound)

M1.1 rendered each semantic cell with its own verb, so the verb *was* the label. In M1.2 every
transfer surface is one frame whose agent/recipient/source slots are filled by role words:

```
GIVE    {SUBJ} gave {RECIP} N obj while {OWNER} had M
            self/gives  -> SUBJ=I,        RECIP=<person>
            other/gives -> SUBJ=<person>, RECIP=me
RECEIVE {SUBJ} took N obj from {SRC} while {OWNER} had M
            self/receives  -> SUBJ=I,        SRC=<person>
            other/receives -> SUBJ=<person>, SRC=me
```
Measured consequence (`audit-final/cue-distribution.json`, `frameDirectionBalance`):

| frame | rows | self_to_other | other_to_self | minority share |
|---|---|---|---|---|
| gives | 520 | 260 | 260 | **0.50** |
| receives | 400 | 200 | 200 | **0.50** |

No **lexical** cue is direction-invariant (`lexicalInvariantCues: []`). The only direction-bearing
cues left are **role words** (`" me "`, `"我"`), which name a participant and are the signal the
relation task is *supposed* to read. Cue-only baselines on the final lock:

| lock | all-cue lookup | lexical-cue lookup (shortcut test) | agent+transferDir (semantic sufficiency) |
|---|---|---|---|
| locked_relation | 0.625 | **0.375** | **1.000** |
| locked_template | 0.250 | **0.167** | **1.000** |

### C.3 Dataset (freeze #3, `slice-rotation 2`)

| partition | rows | purpose |
|---|---|---|
| train | 1358 | every cell × voice × polarity **except** the held-out triple, plus distribution/arithmetic/file/safety families |
| validation | 386 | same distribution, held-out filler slice; **includes 80 multi-clause rows** |
| locked_template | 290 | seen cells and triples, unseen fillers |
| locked_relation | 160 | **the held-out quadrant** `receives/passive/negated`, all four cells |
| locked_composition | 208 | unseen clause pairs (file+distribute, distribute+file, expr+distribute, distribute+expr) |
| locked_unknown | 16 | category C: predicate lexicon absent from training |
| **locked total** | **674** | inside the 500–800 requirement |

Split gates, all `true` except the documented diagnostic: `noExactLeak`, `noNormalizedLeak`,
`noSemanticLeak` (all pairwise overlaps **0**), `heldOutCombinationUnseen`, `allPrimitivesSeen`,
`allPairsSeen`, `allCellsSeenInTraining`, `noLexicalCueIsDirectionInvariant`,
`lexicalCueOnlyInsufficient`, `semanticFeaturesSufficient`, `frameDirectionBalance`.
`noDominantDirectionFlips` is reported as a **diagnostic only**: any locked partition restricts the
semantic cells, so cell-specific cues must shift there. It is unsatisfiable for *any* held-out-cell
design and is not a gate — this is stated in the manifest so the earlier version of my own audit,
which did gate on it, cannot be mistaken for a stricter test.

### C.4 Model (BrainV3, 412,200 trainable params; budget 1.3M)

Frozen INT8 encoder (SHA `beb2ba3a…7045`, tokenizer `5bce7c8b…6a2c`, unchanged from M1.1) →
projection (256) → BiGRU (2×128) → heads: token role, quantity span, entity span,
**predicted** clause starts, agent, transferDir, voice, eventPolarity, predicate, per-clause intent,
participant pointer. Direction and intent are **derived**, never predicted.

Two M1.1 evaluation defects are removed here:
1. **Gold clause spans were fed into the clause-intent head at evaluation time.** M1.2 predicts them.
2. **Confidence was a product of two softmax maxima**, which saturated at 1.00 even on errors.
   M1.2 uses the max of the joint 3×3 `P(agent) ⊗ P(transferDir)`, which behaves as a probability.

---

## D. Locked evaluation (single pass, freeze #3, `4092f23b…`)

`training/nla/m12/reports-final/m12-locked-evaluation-final.json`. Threshold policy frozen to
*validation only*; risk/coverage scope is **single-clause rows**, declared identically for
validation and lock.

| run | heldOut relEdge | whole-example rel | template rel | template intent | multi-clause intent | boundary F1 | joint qty | entity F1 |
|---|---|---|---|---|---|---|---|---|
| **m11-baseline-seed17** | **0.4375** | 0.0000 | 0.4552 | 0.5759 | 0.0000 | 1.0000* | 0.7793 | 0.6864 |
| primary-seed17 | 0.9750 | 0.0000 | 0.8966 | 0.9552 | 0.0769 | 0.8412 | 0.8724 | 0.9626 |
| primary-seed29 | 0.9563 | 0.0000 | 0.8897 | 0.9379 | 0.1298 | 0.8331 | 0.8724 | 0.9356 |
| primary-seed43 | 0.9750 | 0.0192 | 0.9690 | 0.9448 | 0.0385 | 0.8476 | 0.8586 | 0.9567 |
| **primary mean ± std** | **0.9688 ± 0.0108** | **0.0064 ± 0.0111** | **0.9184 ± 0.0439** | **0.9460 ± 0.0087** | **0.0817 ± 0.0458** | **0.8406 ± 0.0073** | **0.8678 ± 0.0080** | **0.9516 ± 0.0139** |
| flat_relation-seed17 | 0.8688 | 0.0096 | 0.8448 | 0.9172 | 0.2644 | 0.8556 | 0.8552 | 0.9565 |
| flat_relation-seed29 | 0.9688 | 0.0000 | 0.9621 | 0.9828 | 0.0240 | 0.8444 | 0.8552 | 0.9459 |
| flat_relation-seed43 | 0.9938 | 0.0000 | 0.8552 | 0.8655 | 0.0048 | 0.8428 | 0.8655 | 0.9523 |
| no_clause_intent-seed17 | 0.8688 | 0.0000 | 0.8414 | 0.8897 | 0.0000 | 0.8249 | 0.8586 | 0.9502 |
| entity_only-seed17 | 0.0000 | 0.0000 | 0.0000 | 0.1621 | 0.0000 | 0.1812 | 0.0000 | 0.9488 |

\* the M1.1 baseline scores 1.0 on clause boundary **because it was given gold clause spans** — it
predicts nothing. This is the exact artefact removed in M1.2 and it is left visible on purpose.

### Acceptance targets (fixed before the lock was opened)

| target | required | measured (primary mean) | verdict |
|---|---|---|---|
| held-out combination relation edge | ≥ 0.80 | **0.9688** | **PASS** |
| whole-example relation exact | ≥ 0.70 | 0.0064 | FAIL |
| template relation exact | ≥ 0.98 | 0.9184 | FAIL |
| template intent exact | ≥ 0.98 | 0.9460 | FAIL |
| multi-clause intent | ≥ 0.70 | 0.0817 | FAIL |
| clause boundary F1 | ≥ 0.90 | 0.8406 | FAIL |
| joint quantity exact | ≥ 0.90 | 0.8678 | FAIL |
| entity span F1 | ≥ 0.85 | **0.9516** | **PASS** |
| incorrect mock dispatch among accepted | ≤ 0.05 | 0.0000 (n=0 accepted at the frozen threshold) | **PASS (vacuous, see §G)** |
| real external invocations | 0 | **0** | **PASS** |

**3 / 9.**

Denominators (seed 29, the reviewer case): held-out relation 154/160; template relation 258/290;
template intent 272/290; composition intent 27/208 whole examples and 226/416 individual clauses;
clause boundary 302 tp / 0 fp / 114 fn; joint quantity 253/290; entity F1 tp/fp/fn = 1082/48/62.

---

## E. The composition result, decomposed

| measurement | primary (mean of 3 seeds) | M1.1 baseline |
|---|---|---|
| held-out quadrant relation edge exact (n=160) | **0.9688** | 0.4375 |
| held-out quadrant **whole** exact (n=160) | **0.9688** | 0.4375 |
| cue-only lookup on the same 160 rows | 0.375 | — |
| agent+transferDir lookup on the same rows | 1.000 | — |
| flat joint relation, same rows | 0.9438 (3 seeds) | — |

The flat ablation is **not** clearly worse on the quadrant (0.9438 vs 0.9688, overlapping ranges), so
the honest reading is: **factorisation is not proven to be the cause of the composition win.** What
is proven is that the win is real, is not a cue shortcut (0.375 is far below 0.9688), and is not
inherited from M1.1's label space (0.4375). The factorisation's measurable benefit shows up
elsewhere — flat relation is 0.84–0.96 on template relation with *higher* variance across seeds.

---

## F. Failure analysis (31 concrete cases, `m12-failure-cases-final.json`)

Sampled 8 failures per partition from `primary-seed29`; totals below are over the sampled cases.

| cause | cases | diagnosis |
|---|---|---|
| `unsupported_predicate` | 16 | 16/16 category-C rows answered instead of abstained, **and** 160/208 composition rows answered `composite`. Both are the same root cause: a **sentence-level** relation head cannot express "this sentence has two predicates". |
| `transfer_confusion` | 9 | 6 in `locked_relation` (agent right, transferDir wrong) + 3 elsewhere |
| `agent_confusion` | 1 | `locked_relation` |
| `other` | 5 | single-clause quantity-span misses on the template lock |

Partition-level failure rates (seed 29): `locked_template` 32/290, `locked_relation` **7/160**,
`locked_composition` 181/208, `locked_unknown` 16/16. Representative cases:

1. `Does docs/IMPLEMENTATION_REPORT.md mention Hugging Face, then Divide 9 candles evenly …`
   gold `inspect|doc|none|none` → predicted `composite|none|none|none` (`unsupported_predicate`)
2. `Does agent.md mention MiniWorld, then Divide 20 coins evenly between 10 people.`
   gold spans `[(0,7),(10,20)]` → predicted `[(0,22)]` (`clause_split`)
3. `我想从朋友那里拿了…` -type held-out `receives/passive/negated` rows account for 6 of the 7
   relation failures; the remaining 153/160 are correct.

---

## G. Confidence, abstention and dry-run dispatch — and an honest limitation

Risk–coverage (scope: single-clause rows, threshold chosen on validation):

| run | chosen threshold | validation coverage @ chosen | locked_relation coverage | locked_relation incorrect among accepted |
|---|---|---|---|---|
| primary-seed17 | 0.0 | 1.00 (incorrect 0.2176) | 1.00 | 0.0250 |
| primary-seed29 | 0.0 | 1.00 (incorrect 0.2228) | 1.00 | 0.0437 |
| primary-seed43 | 0.0 | 1.00 (incorrect 0.2435) | 1.00 | 0.0250 |

The frozen policy ("highest coverage whose validation incorrect-rate ≤ 0.05") **cannot be satisfied
by any threshold**, because on validation the incorrect rate never drops below ≈0.21 — driven by
template rows, not by the held-out quadrant (where the locked incorrect rate at full coverage is
already 0.025–0.044). The policy therefore selects the *highest-coverage* fallback rather than
abstaining, and the dispatch target is met with n = 0 accepted *only on the relation partition*
(all of its rows are negated ⇒ intent `clarify` ⇒ nothing to execute). On `locked_template` the same
model reaches **0.8448 incorrect among accepted** (245/290) because the dispatch check requires the
exact quantity arithmetic and the quantity span is only 87% exact.

**This is the single most important caveat in the report: the dispatch-rate target is NOT
meaningfully satisfied.** It is reported as PASS with n = 0 and is explicitly marked vacuous. A
honest reading is that the pipeline does not yet dispatch reliably; the earlier M1.1 accounting
(112 wrong-but-schema-valid of 569 assembled) is consistent with that.

---

## H. Data ablation: the cue audit is falsifiable — and its limits are exposed

`m12_dataset.py --style confounded` renders the **M1.1 design** (one verb per semantic cell,
everything else identical: same script, same schema, same split audit) and the audit is run on it:

| arm | `lexicalInvariantCues` | cue-only lookup on its lock | split verdict |
|---|---|---|---|
| M1.2 agent-symmetric | `[]` | 0.375 | **passed** |
| M1.1-style confounded | `["gave", "handed", "obtained", "took", …]` | **sufficient** | **rejected** |

The audit rejects the confounded arm and accepts the balanced one, so it is falsifiable and not a
rubber stamp.

**The surprise, and it is important.** Trained on the confounded data (3 seeds) the model scores:

| | heldOut relEdge | whole | template rel | template intent | multi | boundary | joint qty | entity |
|---|---|---|---|---|---|---|---|---|
| confounded arm (mean of 3) | **0.9958** | 0.0080 | **1.0000** | **1.0000** | 0.0719 | 0.8295 | 0.8939 | 0.9458 |
| primary (agent-symmetric) | 0.9688 | 0.0064 | 0.9184 | 0.9460 | 0.0817 | 0.8406 | 0.8678 | 0.9516 |

So on **this** held-out quadrant the shortcut is *not* punished — the confounded arm is better, and
it even satisfies the template targets (1.000) that the primary arm misses. Why: because the held-out
triple is `receives × passive × negated`, and the confounded arm assigns a distinct passive participle
per cell (`taken` vs `obtained`), which happens to remain visible in the passive negated surface. It
memorises the answer rather than computing it.

**Consequence for the headline claim.** The 0.9688 is a genuine composition result *for the balanced
arm*, because the balanced arm has no cue to memorise (measured lexical-cue lookup 0.375 on exactly
those 160 rows, with all lexical cues at 50/50 in training). But the quadrant alone does not
*discriminate* the two designs. A discriminating held-out set must remove the surface form used for
memorisation as well as the triple — e.g. hold out a **passive participle** or the **negation
morpheme** — and that is the first experiment I would run next (see §K).

---

## I. Runtime, resources, safety

| item | value |
|---|---|
| encoder / tokenizer | unchanged, SHA `beb2ba3a…7045` / `5bce7c8b…6a2c` |
| training wall clock | primary 3 seeds 292 s; ablations (3 arms × 3 seeds) 727 s; confounded arm 250 s |
| end-to-end pipeline | 06:47:27Z → 07:43:46Z for the full grid (incl. dataset, features, ablations) |
| threads | 2 (torch) / 2 (onnxruntime); no GPU |
| peak RSS | train ≤ 1.1 GiB, eval ≤ 0.9 GiB — under the 1.5 GiB worker cap |
| host available memory | ≥ 2.9 GiB throughout; the >3 GiB-product OOM was found and fixed by switching `emit()` from materialising the full slot product to sampling |
| real external invocations | **0** — dispatch is dry-run arithmetic inside the evaluator; no tool-calling path exists in `m12_*.py` |
| review barriers | untouched; `src/lib/nla/*` not modified in M1.2 |
| production manifest | unmodified |

## J. Reproducibility and process

Every number is in `training/nla/m12/reports-final/m12-final-report.json`, produced by
`m12_report.py` from the artefacts, not typed by hand.

| artefact | path |
|---|---|
| pre-evaluation freeze (final) | `training/nla/m12/audit-final/pre-evaluation-freeze.json` (`4092f23b…`) |
| semantic / direction audit | `training/nla/m12/audit-final/semantic-direction-audit.json` — regenerate with `m12_semantics.py --audit-dir …` |
| split manifest, leakage, cue distribution | `training/nla/m12/audit-final/{split-manifest,leakage-report,cue-distribution}.json` |
| dataset | `training/nla/m12/data-final/*.jsonl` (674 locked rows, hashes in the freeze) |
| training manifests | `reports-final/training-manifest-final.json`, `…-ablations-final.json` |
| locked evaluation | `reports-final/m12-locked-evaluation-final.json` |
| failure cases | `reports-final/m12-failure-cases-final.json` |
| confounded control | `reports-ablations/m12-locked-evaluation-confounded.json` |
| orchestrator + logs | `scripts/run-m12-pipeline.sh`, `runs/m12-final-20261125T072302Z/{logs,status.tsv}` |
| checkpoints | `training/nla/m12/checkpoints-final/*.pt` (SHA-pinned in the manifests) |

### Evaluation integrity log (stated plainly, because it costs me an argument)

1. **Freeze #1** (`ce57e33e…`) was opened **once** and its numbers used **only** to diagnose four
   defects, all of which were visible on validation: a Chinese frame-cue inconsistency (`向…要` beside
   `从…得到`), an unbalanced factor marginal (30 receives vs 10 gives rows per family), a clause-start
   off-by-one, and a saturating confidence. No hyperparameter, architecture or seed choice was made
   from a locked metric; the fixes were chosen from validation and from first principles.
2. Two *further* defects were found only **after** freeze #2 (`09ce056e…`): `risk_coverage` scored
   multi-clause rows as relation errors (no single gold relation exists for them), and the ablation
   checkpoints were never scored. Both are evaluation-scope bugs, not model changes.
3. Because scripts changed, the run was **re-frozen (#3, `4092f23b…`)** and evaluated on a **freshly
   generated split** (`slice-rotation 2`): `locked_relation` sentence overlap with freeze #1's lock is
   **0 of 160**, and no dataset file is byte-identical to any previous version.
4. The final report is the **only** first-open of freeze #3. Earlier JSON reports remain on disk,
   unedited, with `review.statement` inside each noting that it was used diagnostically.

Given (2), the honest classification floor is `PARTIALLY PASSED`, and I am **not** claiming
`EVALUATION INTEGRITY LIMITED` was fully escaped: two development reads occurred. What is defensible
is that the *final* number comes from data no model in this report was ever selected on.

---

## K. What I would do next (concrete, not a wish list)

1. **Discriminating held-out set.** Hold out an unseen passive participle and the negated passive
   frame for *all* cells at once, so memorisation of a surface form cannot substitute for
   composition. Predicted outcome: the confounded arm collapses toward chance while the balanced arm
   holds — that is the missing control this report exposes.
2. **Clause-positional relation head.** The multi-clause failure (0.0817) is one architectural
   omission: concatenate the predicted clause span's pooled vector (as `score_clauses` already does)
   into the relation head. Expect a large gain; it is ~2k extra parameters.
3. **Training-set size.** The validation↔lock gap for template relation (0.987 → 0.918) is a
   generalisation gap on 1358 training rows; the 2000-row cap leaves headroom.
4. **Dispatch fidelity.** The task requires the exact arithmetic over *copied* spans; the current
   chain is span (0.87 exact) → normalise → op. Normalisation of Chinese numerals inside spans is the
   first thing to instrument, since `normalizable` is not currently required before dispatch.
