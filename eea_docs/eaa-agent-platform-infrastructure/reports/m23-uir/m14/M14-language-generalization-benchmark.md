# M14 Stage 2 — Frozen Language Generalization Benchmark & M14 Acceptance Suite

- **Date**: 2026-11-28 (UTC)
- **Freeze Timing**: **Constructed and SHA-256 frozen strictly BEFORE any M14 model training began.**
- **Builder & Freeze Manifest**:
  - `training/nla/m23-uir/m14/build_frozen_benchmarks.py`
  - `training/nla/m23-uir/m14/benchmarks/m14_lang_gen_benchmark_v1.json`
  - `training/nla/m23-uir/m14/benchmarks/m14_acceptance_suite_v1.json`
  - `training/nla/m23-uir/m14/benchmarks/m14_benchmarks_freeze_manifest.json`

---

## 1. Anti-Overfitting Design Principle

MLM validation loss alone does **not** prove language understanding — especially when `56.45%` of Chinese tokens under E5's frozen `T5_symbol_preserving` (`2,172` vocab) are 3-token UTF-8 byte sequences where local byte syntax can deflate cross-entropy without genuine semantic learning. Therefore, M14 freezes **two complementary, zero-leakage evaluation suites** before any gradient update:

1. **M14 Language Generalization Benchmark v1 (`160` unseen items across Categories A–H)**
2. **M14 Structured Acceptance Suite v1 (`48` unseen items across 12 capabilities)**
3. **Held-out Document-Disjoint Corpus Test Split (`m14_corpus_test.jsonl`, `590` segments, `188` docs, `79,288` E5 tokens)** — reporting **both all-token and non-byte lexical-token perplexity** separately across `zh`, `en`, and `mixed`.

All historical E5 benchmarks (`Phase 5 60Q`, `Studio 4Q`, `Phase 2`, `Phase 6`, `Counterfactual Coref 10Q`, `Bench B`, `Bench C`, `Frozen 15Q`) remain **strictly unmodified regression-only suites** and are never presented as fresh independent acceptance benchmarks.

---

## 2. Pre-Training Zero-Leakage Audit & SHA-256 Freeze Manifest

| Frozen Artifact | Items | Categories / Caps | Bytes | SHA-256 |
|---|---:|---:|---:|---|
| `m14/benchmarks/m14_lang_gen_benchmark_v1.json` | 160 | 8 (A–H) | 107,855 | `8171853260496894e3cd4d2c5b1b23c43a36f6d7f9a016c70145910c8a033b4c` |
| `m14/benchmarks/m14_acceptance_suite_v1.json` | 48 | 12 | 21,307 | `bed6ea6c4da39d1a9b1b9f33639ea6410e77904c98ab7a41de23c5a16cd507fd` |

- **Leakage Audit vs `m14_corpus_train.jsonl` (`6,909` segments / `922,490` E5 tokens)**:
  - Benchmark text variants checked: **`372`**
  - Exact overlap with training split: **`0`**
  - Near-duplicate overlap (character 5-gram Jaccard `>= 0.50`): **`0`**

---

## 3. Language Generalization Benchmark Structure (Categories A–H, 160 Items)

| Category | Code | Items (EN / ZH / Mix) | Linguistic Phenomenon Evaluated | Scoring Metrics |
|---|---|---:|---|---|
| A. Lexical Knowledge | `A_lexical` | 20 (10 / 10 / 0) | Synonyms vs antonyms, directional polarity (`increase/decrease`, `提高/降低`, `推迟/提前`, `充足/不足`, `轻/重`) | Contextual cloze PLL accuracy + representation cosine triplet accuracy |
| B. Contextual Meaning / Polysemy | `B_contextual_polysemy` | 20 (10 / 10 / 0) | Context-dependent disambiguation (`bank`, `light`, `charge`, `spring`, `fair`, `scale`, `right`; `打`, `开`, `意思`, `关系`, `表面`, `结果`) | Contextual cloze PLL accuracy + representation sense-triplet accuracy |
| C. Syntax & Grammar | `C_syntax_grammar` | 20 (10 / 10 / 0) | EN agreement/tense/clauses; ZH classifiers (`本/条/棵`), correlatives (`虽然...但是`), `把`/`被` voice | Minimal-pair cloze PLL (`PLL(grammatical) > PLL(ungrammatical)`) |
| D. Semantic Relations | `D_semantic_relations` | 20 (10 / 10 / 0) | Causal, temporal (`先...然后`), comparative, conditional (`unless`/`假如`), negation scope | Minimal-pair cloze PLL (`PLL(entailed) > PLL(contradicted)`) |
| E. Compositional Generalization | `E_compositional_gen` | 20 (10 / 10 / 0) | Novel unseen entity+attribute+relation compositions (swapped labels, transitive comparisons, exclusion rules) | Minimal-pair cloze PLL (`PLL(valid) > PLL(invalid)`) |
| F. Bilingual & Cross-Lingual | `F_bilingual_alignment` | 20 (0 / 0 / 20) | 10 unseen EN↔ZH semantic alignment retrieval triplets + 10 novel ZH+EN code-switched cloze pairs | Cross-lingual cosine triplet accuracy + code-switch cloze PLL |
| G. Symbol, Numeric & Unit Context | `G_symbol_numeric_unit` | 20 (10 / 10 / 0) | Natural prose integrating `+20%`, `25% off`, `1:4`, `km/h`, `→`, `−6°C`, `( )`, `×`, `L/mL`, probability | Contextual cloze PLL accuracy |
| H. Long-Context Multi-Sentence | `H_long_context_discourse` | 20 (10 / 10 / 0) | 3–4 sentence passages (`80–160` E5 tokens) with cross-sentence pronouns, former/latter, distant causes | Long-range contextual cloze PLL accuracy |

### Scoring Protocol (Leak-Free & Apples-to-Apples Across `E0`–`E4`)
1. **Span-Masked Pseudo-Log-Likelihood (Span-PLL) Cloze Accuracy (150 minimal-pair cloze items across A–H)**:
   - For each item's `sent_good` and `sent_bad`, locate the exact E5 token span corresponding to `[BLANK]` (`good` vs `bad`).
   - Mask **ALL tokens of the target span simultaneously** (preventing any partial subword or UTF-8 byte leakage!), compute the mean per-token log-probability assigned by `MLMHead` to the target span tokens, and score `1` iff `mean_logp(good) > mean_logp(bad)`.
   - Also report **mean log-probability margin** `mean(logp(good) - logp(bad))` and **strict random-chance reference (`50.0%`)**.
   - For fair comparison against `E0` (frozen `E5_CorefCombined`, which has no trained `MLMHead`), we evaluate **BOTH**:
     - `E0_raw`: untouched E5 with randomly initialized `MLMHead` (verifies chance ~`50%`), AND
     - **`E0_FrozenProbe`**: **100% frozen E5 backbone** with ONLY the lightweight `MLMHead` trained on the exact same training data (isolating how much linguistic knowledge was ALREADY inside frozen E5 representations vs genuinely gained by updating E5's backbone in `E1`–`E4`!).
2. **Parameter-Free Representation Geometry Triplet Accuracy (50 unseen triplets: 20 Cat A + 20 Cat B + 10 Cat F cross-lingual)**:
   - Uses ONLY the encoder's L2-normalized pooled sequence representations (`ctx_rep = mean_pool(h_seq)`), with **zero dependence on `MLMHead`**!
   - Scores `1` iff `cos(h(anchor), h(positive)) > cos(h(anchor), h(negative))`, directly measuring whether `E1`–`E4` genuinely improve semantic & cross-lingual geometry over frozen `E0`!

---

## 4. New Frozen M14 Structured Acceptance Suite (48 Unseen Tasks, 12 Capabilities)

| # | Capability | Count | Eval Type | What It Verifies |
|---:|---|---:|---|---|
| 01 | `01_lexical_disambiguation` | 4 | Language Cloze | Unseen EN/ZH polysemy sense selection |
| 02 | `02_synonym_antonym_polarity` | 4 | Language Cloze | Unseen directional polarity (`raise/slash`, `上调/打折`, `下降/飙升`) |
| 03 | `03_paraphrase_robustness` | 4 | E5 End-to-End Pair | Exact accuracy AND prediction consistency across surface paraphrases |
| 04 | `04_multi_sentence_reference` | 4 | Language Cloze | Cross-sentence entity & referent tracking |
| 05 | `05_clause_boundary_negation` | 4 | Language Cloze | Concessive (`although`/`尽管`) & negation scope |
| 06 | `06_comparative_temporal_causal` | 4 | Language Cloze | Temporal/causal/comparative reasoning |
| 07 | `07_bilingual_code_switch` | 4 | Language Cloze | Genuine ZH+EN code-switched comprehension |
| 08 | `08_symbolic_numeric_prose` | 4 | E5 End-to-End | Unseen `( )`, `×`, `−`, `%`, `/` in natural prose |
| 09 | `09_entity_coreference_swap` | 4 | E5 End-to-End | Brand-new EN/ZH counterfactual entity-swap ratio pairs |
| 10 | `10_multi_step_word_problem` | 4 | E5 End-to-End | Unseen 2–3 step EN/ZH quantitative reasoning |
| 11 | `11_unit_rate_conversion_prose` | 4 | E5 End-to-End | Unseen natural unit-rate & conversion tasks |
| 12 | `12_abstention_missing_info` | 4 | E5 End-to-End | Unseen underspecified prompts expecting `missing_info`/`needs_clarification` |
