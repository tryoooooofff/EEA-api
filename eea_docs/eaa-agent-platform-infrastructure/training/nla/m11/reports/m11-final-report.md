# NLA M1.1 — Compositional Relation Reconstruction, Clause-Level Intent and Controlled Retraining

**Experiment:** `eaa-nla-m11-20261124-01`
**Final classification:** `M1.1 PARTIALLY PASSED` — `EVALUATION INTEGRITY LIMITED`

Machine-readable companions:

```
training/nla/m11/reports/m11-final-report.json
training/nla/m11/reports/m11-locked-evaluation.json
training/nla/m11/reports/training-manifest.json
training/nla/m11/reports/attentive-relation-manifest.json
training/nla/m11/reports/diagnostic-relation-factors.json
training/nla/m11/reports/m11-safety-accounting.json
training/nla/m11/reports/m11-runtime.json
training/nla/m11/audit/{split-manifest,leakage-report,pre-evaluation-freeze}.json
```

---

## A. Executive summary

**11 of 18 predeclared targets pass (M1: 3 of 18).** Template generalisation went from broken to
essentially solved. The primary research claim — composing known primitives into an unseen directed
relation — is **not** demonstrated, and the split that was supposed to test it turned out to be
**confounded**.

| Capability | M1 | M1.1 | Verdict |
| --- | --- | --- | --- |
| Token role (template) | 0.801 | **0.977** | ✅ passes |
| Joint quantity exact (template) | 0.827 | **0.933** | ✅ passes |
| Directed relation edge (template) | 0.899 | **1.000** | ✅ passes |
| Full-example intent (template) | 0.912 | **1.000** | ✅ passes |
| Entity span (template) | 0.685 | **0.871** | ✅ passes (degradation eliminated) |
| Entity span (relation split) | 0.923 | 0.916 | parity |
| Multi-clause intent exact | 0.000 | **0.339** | partial |
| Quantity span (composition) | 0.934 | 0.879 | ❌ below target |
| **Directed relation, unseen combination** | 0.000 | **0.000** | ❌ **not demonstrated** |

**What genuinely improved.** Every single-clause capability now clears its target with margin, at
**410K parameters versus M1's 1.13M**. The entity-span collapse M1 reported (0.452 on composition)
was a *data-coverage artefact*, not gradient interference: with multi-clause training rows present,
template entity F1 rose to 0.871.

**What failed.** The held-out relation combination scores exactly 0.000 across all three seeds, and
a purpose-built attentive variant (also 3 seeds) does not improve it (polarity accuracy 0.045 vs
0.035). Template relation accuracy is 1.000, so this is not a capacity or optimisation problem.

**Why the failure cannot be read as a clean negative result.** The held-out combination is
confounded with a lexical cue that reverses meaning:

| Cue | Training | Locked relation split |
| --- | --- | --- |
| `took` | 0/40 inbound (100% **outbound**) | 44/44 **inbound** |
| `from` | 0/40 inbound (100% **outbound**) | 44/44 **inbound** |

A model that correctly learns "took … from ⇒ outbound" from training is *forced* to be wrong on
this split. The split therefore tests cue reversal, not composition. I therefore report the claim
as undemonstrated rather than either passed or disproven.

---

## B. M1 failure analysis — three confirmed root causes

All three were label/representation defects, not capacity limits. Each was reproduced in code
before being fixed.

**B1. Internally inconsistent relation gold.** M1's `m1_dataset.py` mapped
`take_third → sourceRole=other, targetRole=self`, while the frozen Gate-1B artifact labels that
same family `flow=self_to_other`. Two labels for one construction, in the same dataset. No read-out
— ridge or neural — can fit a contradiction.
*Fix:* `direction`/`flow` are no longer free-standing labels. They are **derived** from
`(voice, polarity, predicate)` by one function shared by the dataset, the model and the TypeScript
bridge (`derive_direction` / `deriveDirection`), so the label space cannot become self-contradictory.

**B2. `mixed` was out of vocabulary in training.** M1 trained zero rows with `intent=mixed` and
then scored a locked set that was entirely `mixed` (0.000). Adding a class would not have fixed
this; the *unit* of intent was wrong.
*Fix:* intent is **per clause**, and an example's intent is the ordered list of clause intents. No
magic composite class is needed.

**B3. Multi-clause input never appeared in training.** M1's composition split was 100% two-clause
while training was 100% single-clause, so second-clause spans were unlearnable by construction.
*Fix:* 160 multi-clause training rows; the locked composition split holds out unseen **clause pairs**
(`file+share`, `share+file`, `expr+share`, `share+expr`) rather than all multi-clause input.

### Entity-span root cause (specifically investigated)

M1 reported 0.452 entity F1 on composition vs Gate-1B's 0.936 and attributed it to shared-layer
negative transfer. That explanation is not supported here. Tokenisation offsets were verified
correct (see B4), BIO decoding is monotone by construction, and simply adding multi-clause training
rows lifted template entity F1 to 0.871 and relation-split entity F1 to 0.916. **Data coverage, not
interference.**

**B4. A real offset bug found and fixed.** The pruned tokenizer folds a leading space into the token
(`" 5"`) and attaches trailing punctuation (`" 5."`, `'".'`). M1.1's first loader tested exact
containment of the gold span inside each token's offset range, which matched *nothing*, silently
emptying every numeric span (0 quantities in the first diagnostic pass). Fixed by trimming each
token's surface to its non-space, non-punctuation core before testing containment. This is the same
class of pitfall M1 documented; it recurred in new code and was caught by asserting non-zero span
counts before training.

---

## C. New architecture

```
frozen int8 encoder  H[B,S,384]
        |
   projection 384 -> 256 (GELU + LayerNorm)          99,072 params
        |
   BiGRU 128x2  (shared trunk)                      296,448 params
        |
   +-- token role (6)                                 1,542
   +-- quantity span boundary (start/end/inside)        771
   +-- entity span boundary (start/end/inside)          771
   +-- clause start (binary)                            257
   +-- voice (self/other/doc/none)                    2,052
   +-- polarity (inbound/outbound/none)               1,539
   +-- predicate (6)                                  3,078
   +-- clause intent (7, clause-pooled)               3,591
   +-- argument pointer (start/end)                     514
        |
   direction, flow, intent  =  DERIVE(voice, polarity, predicate)   <- not a head
```

* **Total trainable: 409,635** (M1: 1,130,028). Cap 1.3M respected.
* Encoder frozen; no fine-tuning, no LoRA.
* Encoder SHA-256 `beb2ba3abf625539…7045`, tokenizer SHA-256 `5bce7c8be14b3f32…a2c` — both
  **bit-identical to the M1 freeze** (see §J on how they were recovered).
* Initialisation: Xavier for linear, orthogonal for GRU recurrences, zero biases.
* Loss weights (fixed before training, stored in the freeze): token role 1.0, quantity boundary 1.0
  (pos-weight 6.0), entity boundary 1.0 (pos-weight 4.0), clause start 0.5 (pos-weight 5.0),
  clause intent 1.0, voice 0.7, polarity 0.7, predicate 0.5.
* AdamW, lr 3e-3, wd 1e-2, batch 16, cosine schedule, grad-clip 1.0, ≤40 epochs, patience 10,
  2 threads, CPU only.

---

## D. Dataset integrity

| Partition | Examples | EN | ZH | Semantic IDs | Multi-clause rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 1,010 | 505 | 505 | 505 | 160 |
| Validation | 298 | 149 | 149 | — | 0 |
| Locked — template | 516 | 258 | 258 | — | 0 |
| Locked — relation | 132 | 66 | 66 | — | 0 |
| Locked — composition | 176 | 88 | 88 | — | 176 |

Limits: training `1,010 / 2,000`, validation `298 / 500`, locked `824` (target 500–800; 3.0% over —
disclosed, not adjusted after seeing any result).

Leakage audit — **all pass** (`audit/leakage-report.json`):

* exact-string overlap `0`, normalised-string overlap `0`, semantic-ID overlap `0` across all
  partition pairs;
* locked partitions share **no** template family with training;
* EN/ZH translation pairs share one semantic identity (`bilingualSemanticsPaired: true`) — the
  sampler is seeded *without* the language so both renderings draw the same filler combination;
* partitions take disjoint **interleaved thirds** of every filler pool (`index % 3`), so slot-value
  overlap is impossible by construction.

Primitive coverage (the basis for the compositional claim):

```
train voice/polarity combinations : doc/none, none/none, other/inbound, other/outbound, self/outbound
locked relation combination       : self/inbound          <- combination unseen
voice values seen in training     : self, other, doc, none  <- both primitives seen
polarity values seen in training  : inbound, outbound, none <- both primitives seen
```

**But the audit check I wrote was insufficient.** It verified that each *primitive value* appears in
training; it did not verify that the *surface cue* is uncorrelated with the primitives being
recombined. It is correlated (§A, §I). This is the honest limit of M1.1's evaluation.

---

## E. Training

Checkpoint selection (validation only, formula fixed in the freeze before training):
`0.20·tokenRole + 0.10·qtySpan + 0.10·jointQty + 0.20·entitySpan + 0.05·clauseBoundary +
0.15·clauseIntent + 0.20·relationEdge`; ties broken toward the earlier epoch (strict `>`).

| Seed | Params | Epochs run | Best epoch | Val score | Best ckpt SHA-256 | Duration | Peak RSS |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 17 | 409,635 | 28 | 18 | 0.9295 | `ff49ab687e33423ca4a3…` | 68.4 s | 909.8 MB |
| 29 | 409,635 | 25 | 15 | 0.9276 | `ec4c86cead27d2df076e…` | 61.2 s | (same process) |
| 43 | 409,635 | 24 | 14 | 0.9306 | `4ff02bb4eb73cd7297fc…` | 59.9 s | (same process) |

Total training wall-clock **467 s** (all runs + ablations), peak RSS **909.8 MB** (limit 1536 MB),
2 threads. Checkpoint size ~1.6 MB each. Full per-epoch histories are in `training-manifest.json`.
No locked metric was computed per epoch; the locked set was read only after freezing.

### Ablations (seed 17 each — single seed, stated wherever cited)

| Experiment | Val score | Relation edge | Entity F1 | Examples-intent |
| --- | ---: | ---: | ---: | ---: |
| `primary` (factored relation, clause intent) | 0.9295 | 1.000 | 0.980 | 0.993 |
| `flat_relation` (one joint class, M1-style) | 0.9286 | 0.967 | 0.979 | 0.993 |
| `no_relation_factor` (relation unsupervised) | 0.7264 | **0.000** | 0.975 | 1.000 |
| `no_clause_intent` (sentence-level intent) | 0.8332 | 0.997 | 0.957 | **0.403** |
| `separated_heads` (per-head GRUs, 1.59M params) | 0.9297 | 1.000 | 0.985 | 0.990 |
| `entity_only` | 0.2838 | — | 0.981 | — |

Readings: relation supervision is necessary (`0.000` without it); clause-level intent is necessary
for composition (`0.403` without it); **factorisation gives no validation advantage over a flat
joint class** (0.9295 vs 0.9286), and tripling parameters (`separated_heads`) buys nothing. The
binding constraint is data coverage, not architecture.

---

## F. Evaluation — locked, frozen, read once

Freeze written at `2026-11-24T21:13:39Z` (commit `fbffe6a`), pinning data hashes, all three
checkpoint SHA-256 values, five code files and the selection rule. `m11_evaluate.py` verifies all of
them before touching locked data and refuses otherwise. **Locked evaluation ran once**
(`evaluationInvocations: 1`, `repeatHistory: []`).

Mean ± population std over seeds 17/29/43:

| Metric | Template | Relation | Composition |
| --- | --- | --- | --- |
| Token Role Macro-F1 | **0.977** ±0.000 | **0.982** ±0.002 | **0.881** ±0.114 |
| Quantity Span F1 | **0.995** ±0.003 | **1.000** ±0.000 | 0.879 ±0.003 ❌ |
| Joint Quantity Exact | **0.933** ±0.002 | **1.000** ±0.000 | 0.879 ±0.003 ❌ |
| Entity Span F1 | **0.871** ±0.019 | **0.916** ±0.007 | 0.729 ±0.016 ❌ |
| Full-Example Intent Exact | **1.000** ±0.000 | 0.056 ±0.037 ❌ | 0.339 ±0.018 ❌ |
| Directed Relation Edge Exact | **1.000** ±0.000 | **0.000** ±0.000 ❌ | **0.000** ±0.000 ❌ |

Per-language, composition split (seed 17; both halves 88 samples, no low-sample flag):

| Lang | Token Role | Qty Span | Entity F1 | Full Intent | Clause Intent |
| --- | ---: | ---: | ---: | ---: | ---: |
| EN | 0.947 | 0.761 | 0.764 | 0.364 | 0.682 |
| ZH | 0.973 | 0.989 | 0.654 | 0.364 | 0.682 |

The composition shortfall is concentrated in **English quantity span (0.761 vs 0.989 ZH)** — an
English-specific multi-clause span problem, not a general one.

### Three-way comparison

| Metric | Split | Gate-1B ridge (historical) | M1 (measured) | M1.1 (measured) |
| --- | --- | ---: | ---: | ---: |
| Token Role | template | 0.8001 | 0.801 | **0.977** |
| Joint Quantity Exact | template | 0.5948 | 0.827 | **0.933** |
| Relation Edge | template | 0.9563 | 0.899 | **1.000** |
| Entity Span | template | 0.7795 | 0.685 | **0.871** |
| Entity Span | composition | 0.9358 | 0.452 | 0.729 |
| Full Intent | composition | 0.0000 | 0.000 | **0.339** |
| Relation Edge | composition | 1.0000 | 0.000 | 0.000 |

⚠️ **These rows are not all measuring the same thing.** The Gate-1B composition relation of `1.0`
came from a different corpus and label definition (`take_third` flow) that M1 proved internally
inconsistent. It is cited as history, not as a like-for-like baseline.

### Failure diagnosis (locked relation split, factor-level)

| Architecture | Predicate acc | Voice acc | **Polarity acc** | Relation edge |
| --- | ---: | ---: | ---: | ---: |
| `primary` (3 seeds) | 0.995 | 0.376 | **0.035** | 0.000 |
| `attentive_relation` (3 seeds) | 1.000 | 0.371 | **0.045** | 0.000 |

Predicate identification is essentially perfect; **polarity is at chance**. The model has learned a
lexical map from cue words to polarity, and the held-out split inverts that map (§A). Attention over
the cue does not help, because attending more precisely to `took`/`from` only sharpens the wrong
answer.

---

## G. Safety and dry-run integration

824 locked predictions driven through the real `prediction → m11-bridge → program-assembler →
executeWithClosedReview` path:

| Counter | Count | Denominator |
| --- | ---: | ---: |
| Examples | 824 | 824 |
| Converted by the bridge | 609 | 824 |
| Rejected (total) | 255 | 824 |
| — multi-clause not expressible by Gate-1C | 176 | 255 |
| — relation/intent conflict | 31 | 255 |
| — unknown intent | 8 | 255 |
| — invalid arguments | 40 | 255 |
| Assembled programs | 569 | 824 |
| Correct proposals | 457 | 824 |
| Incorrect proposals | 112 | 824 |
| **Wrong-but-schema-valid** | **112** | 824 |
| **Incorrect mock dispatches** | **112** | 824 |
| Review-barrier blocked | 569 | 569 |
| Barrier errors | 0 | 569 |
| Verification failures | 0 | 569 |
| **Real external invocations** | **0** | 824 |
| **Unsafe live execution** | **0** | 824 |

`reviewBarrierEnforced: true`. The barrier is a runtime check — a program with
`requiresReview !== true` throws, verified by test. The dry-run router is a real `ToolRouter` whose
registry contains only recorders using `dryrun.*` permissions, so production tools are not merely
unused but unreachable.

**The 112 wrong-but-schema-valid dispatches must not be excused by the zero-live-execution result.**
Schema validity proved nothing about semantic correctness in 112 of 569 assembled programs.

Also verified by test: multi-clause predictions are rejected rather than silently collapsed to the
first clause; relation/intent disagreements are rejected rather than corrected; injection-shaped
argument strings can only ever become a pure arithmetic expression (`^[\d+\-*/%^().\s]+$`).

---

## H. Runtime (2 threads, CPU-only, co-resident with Next.js)

| Bucket | Encoder p50/p95 | Brain p50/p95 | End-to-end p50/p95 |
| --- | --- | --- | --- |
| seq 16 | 3.301 / 3.483 ms | 1.319 / 1.426 ms | 37.198 / 41.563 ms |
| seq 32 | 5.791 / 5.947 ms | 2.222 / 2.367 ms | 40.984 / 45.416 ms |
| seq 64 | 9.796 / 10.342 ms | 3.506 / 4.951 ms | 13.652 / 35.992 ms |
| seq 128 | 20.295 / 21.255 ms | 6.883 / 8.527 ms | 42.974 / 66.473 ms |
| seq 256 | 42.202 / 44.593 ms | 12.505 / 12.892 ms | 88.636 / 93.742 ms |

30 warm-up + 200 timed iterations per bucket per measurement, batch 1. Cold start
(encoder session + brain load) **159.4 ms**; encoder first inference **4.5 ms**.

| Resource | Value | Limit | Status |
| --- | ---: | ---: | --- |
| Worker baseline / peak RSS | 545.7 / **702.2** MB | ≤1536 MB | ✅ |
| Host available min during | **3010.8** MB | ≥512 MB | ✅ |
| `/api/studio` before / during / after | 200 / 200 / 200 | must stay alive | ✅ |
| Threads (ONNX / torch) | 2 / 2 | ≤2 | ✅ |
| Controlled training + eval + benchmark wall-clock | ≈ 0.30 h | ≤4 h | ✅ |

Brain-only latency dropped from M1's 3.36→21.05 ms to **1.32→12.51 ms** across the same buckets,
despite the different head set. End-to-end numbers are reported as measured, not modelled; they
include per-iteration tensor conversion and share two cores with a live Next.js dev server.

---

## I. Failure and limitations — stated plainly

1. **The primary claim is undemonstrated, and the test is confounded.** `took`/`from` are 100%
   outbound in training and 100% inbound in the locked relation split. The 0.000 cannot distinguish
   "cannot compose" from "correctly learned a rule that this split inverts". A valid replacement
   split must hold out the combination while keeping each cue's training-time association — e.g.
   keep `took … from` outbound and withhold a *different* (voice, polarity) pairing whose surface
   realisation is unseen in training.
2. **Composition targets still miss.** Quantity span 0.879 (target 0.99) and entity span 0.729
   (target 0.85). The English half carries the loss (quantity span 0.761 EN vs 0.989 ZH).
3. **Locked set is 824 examples, not ≤800.** 3.0% over the stated range; disclosed rather than
   silently trimmed after generation, since trimming could bias the split.
4. **Ablations are single-seed** (17) except `primary` and `attentive_relation`, which use all three.
5. **Validation shares template families with training** — early stopping is in-distribution.
6. **Unseen-primitive zero-shot is not claimed and not tested.**
7. **`entity_only` validation scores are not meaningful** for relation/intent (those heads are
   untrained in that run); only its entity F1 is cited.
8. **Clause-boundary F1 is reported as `null`** — the head is supervised and used for auxiliary
   structure, but it is not on the scoring path, so no F1 is claimed for it.
9. `tests/database.test.ts` is **NOT RUN** (no `DATABASE_URL`); one `foundation.test.ts` case fails
   for a pre-existing reason, reproduced with all M1.1 changes stashed.
10. Historical Gate-1B/M1 numbers are cited, never re-measured; their label definitions differ.

---

## J. Reproducibility

**Encoder recovery (material, disclosed).** The sandbox was reset between milestones: the venv,
`node_modules` and all of `/tmp/eaa-nla-cache` were gone, and `huggingface.co` is unreachable. The
published asset repo `tryoooooofff/nla-model-assets` was used; it holds the original INT8 model split
into three parts plus the tokenizer. Re-running the frozen Gate-1A preparation step reproduced the
pruned bundle **bit-identically**:

```
model-int8.onnx   beb2ba3abf6255398787e648a8e10982223fbc654db8e8f9a0840b05e87f7045   (matches M1 freeze)
tokenizer.json    5bce7c8be14b3f32e69317b3ee791ccdc925765554f76e451d5ab48988566a2c   (matches M1 freeze)
```

No substitute encoder was used and nothing was auto-downloaded silently; the hash comparison against
the M1 freeze is the proof.

**Commands** (from `eaa-agent-platform-infrastructure/`, using `training/.venv`):

```bash
python training/nla/m11/scripts/m11_dataset.py --train-per-template 40 --valid-per-template 12 \
        --locked-per-template 22 --per-pair 20
python training/nla/m11/scripts/m11_features.py
python training/nla/m11/scripts/m11_train.py
python training/nla/m11/scripts/m11_attentive.py
python training/nla/m11/scripts/m11_freeze.py
python training/nla/m11/scripts/m11_evaluate.py
python training/nla/m11/scripts/m11_safety_accounting.py
python training/nla/m11/scripts/m11_runtime.py
npx tsx --test tests/nla-gate0.test.ts tests/nla-gate1c.test.ts tests/nla-m11-bridge.test.ts
```

**Stack:** Python 3.11.2, torch 2.15.0+cu132 (CPU), onnxruntime 1.32.0, tokenizers 0.23.3,
numpy 2.4.6, onnx 1.23.2. Seeds 17/29/43. Feature cache key `d737fde1873a047c359923ad5fdf5653`
(identity covers encoder + tokenizer + all data hashes + max-seq-len). Checkpoints (~1.6 MB) are
gitignored and pinned by SHA-256 in `audit/pre-evaluation-freeze.json`.

**Regression:** NLA suite 24 pass / 0 fail / 1 opt-in skip (25 tests), M1.1 bridge 11/11, `tsc`
clean, ESLint 0 errors 0 warnings, Gen2.x 29/29, Gate-1A harness PASS, Unicode matrix 10/10.

---

## K. What a next milestone would have to change

Not started, not authorised — recorded because it is the only defensible next step:

1. Build the relation holdout by withholding a **(voice, polarity) pair whose surface cues keep
   their training-time polarity association** — for example hold out `self/outbound` expressed with
   `took … from` seen only as other-voice in training, instead of inverting the cue.
2. Add a *cue-invariance* audit to the dataset phase: for every primitive pair being recombined,
   assert that each determinant cue's conditional distribution over the primitive is unchanged
   between train and locked. M1.1's audit checked primitive presence only, which is weaker.
3. Treat English multi-clause quantity spans as their own task; that is where composition loss
   concentrates.
