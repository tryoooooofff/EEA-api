# M14 Stage 2 — Stage 4: Legal Bilingual Corpus Expansion, License Audit & Verified Token Accounting

**Built At (UTC):** `2026-11-29T16:18:10Z`  
**Corpus Pipeline Script:** `training/nla/m23-uir/m14/stage2/stage4_fetch_and_build_corpus.py`  
**Audit Artifact:** `training/nla/m23-uir/m14/stage2/artifacts/corpus_audit.json`  
**Frozen Stage 2 Acceptance Benchmark (Frozen BEFORE Corpus Build):** `training/nla/m23-uir/m14/stage2/benchmarks/m14_stage2_acceptance_v1.json` (`SHA-256: 24c2972e308dc4d0...`)

---

## 1. Honest Verified Scale vs External `50M–150M` Pretraining Target

In strict compliance with Section 12 rules (**never report intended token counts as completed token counts**):

| Metric | Stage 1 Pilot Baseline | **Stage 2 Verified Sandbox Corpus (Completed)** | External GPU Production Target (Not Run Locally) |
|---|---:|---:|---:|
| Verified Open-License Sources | 8 | **20 external repos + 1 repo-authored + parallel aligned** | Above + Wikipedia ZH/EN dumps + OpenWeb/CC-BY textbooks |
| Clean Documents (`train / val / test`) | `6,340 / 334 / 334` | **`37,871 / 4,578 / 4,969` (`47,418` total)** | `~500K–1.5M` docs |
| Disjoint Cross-Lingual Doc Groups | — | **`19,195 / 1,457 / 1,409` (`22,061` total; 0 overlap)** | Document-group disjoint |
| Verified Clean Characters | `~2.1M` | **`17,997,985` (`13.98M` train / `1.84M` val / `2.18M` test)** | `~120M–350M` chars |
| **Verified `S2-12K` Tokens** | `~0.92M` (`T5`) | **`8,808,854` (`6,987,380` train / `850,500` val / `970,974` test)** | **`50M–150M` tokens** (requires unblocked Wikimedia/HF egress + single GPU) |
| **Verified `S2-24K` Tokens** | — | **`7,915,794`** | — |
| **Verified Train Token Ratio (ZH / EN / Mixed)** | — | **`39.56% ZH / 51.86% EN / 8.58% Mixed`** | Target `~45% / ~45% / ~10%` |

**Why sandbox acquisition stops at `8.81M` verified tokens (`~9.6×` larger than Stage 1):** As verified in Stage 1 (`M14-compute-feasibility.md`), sandbox egress blocks `dumps.wikimedia.org`, `huggingface.co`, and `www.gutenberg.org` (`TLS/SSL EOF`), while permitting `codeload.github.com` (`HTTP 200`), and sandbox disk is `12.6 GiB` free. Rather than fabricate counts or ingest non-commercial/unlicensed dumps, Stage 2 collected the largest clean, strictly license-verified, general-domain bilingual corpus reachable over GitHub HTTPS (`8.81M` verified tokens) and documents the exact external `50M–150M` corpus expansion recipe below.

---

## 2. Per-Source Legal & License Audit (Accepted Sources)

Every repository's license file was downloaded, inspected, and checked programmatically against Non-Commercial (`NC`) restrictions (raising a hard error if `non-commercial` or `by-nc` appears):

| Source ID | Repository | Verified License (SPDX) | Attribution | ShareAlike | Commercial OK | Extracted Size | Archive SHA-256 (prefix) |
|---|---|---|---:|---:|---:|---:|---|
| `ud_en_ewt` | `UniversalDependencies/UD_English-EWT` | `CC-BY-SA-4.0` | Yes | **Yes** | Yes | `18.86 MB` | `3f2a10e352` |
| `ud_en_pud` | `UniversalDependencies/UD_English-PUD` | `CC-BY-SA-3.0` | Yes | **Yes** | Yes | `1.43 MB` | `9c4de79bcf` |
| `ud_en_atis` | `UniversalDependencies/UD_English-Atis` | `CC-BY-SA-4.0` | Yes | **Yes** | Yes | `3.47 MB` | `13637b58c0` |
| `ud_zh_gsdsimp` | `UniversalDependencies/UD_Chinese-GSDSimp` | `CC-BY-SA-4.0` | Yes | **Yes** | Yes | `11.65 MB` | `59fc02b933` |
| `ud_zh_pud` | `UniversalDependencies/UD_Chinese-PUD` | `CC-BY-SA-3.0` | Yes | **Yes** | Yes | `2.22 MB` | `c8ac6f7548` |
| `ud_zh_cfl` | `UniversalDependencies/UD_Chinese-CFL` | `CC-BY-SA-4.0` | Yes | **Yes** | Yes | `0.65 MB` | `f9247c6bfb` |
| `cmrc2018` | `ymcui/cmrc2018` | `CC-BY-SA-4.0` | Yes | **Yes** | Yes | `25.61 MB` | `a88ea2f559` |
| `squad_v11` | `rajpurkar/SQuAD-explorer` | `CC-BY-SA-4.0` (passages) / `MIT` | Yes | **Yes** | Yes | `35.14 MB` | `e7a3ae8a12` |
| `gsm8k_train_only` | `openai/grade-school-math` | `MIT` | Yes | No | Yes | `4.17 MB` | `8d85cefe73` |
| `zh_wordseg_cc0` | `mcodelook/ChineseWordSeg-SentencesExamples` | **`CC0-1.0` (Public Domain)** | No | No | Yes | `8.12 MB` | `82a0afa708` |
| `crecil_zh_dialogue` | `bistu-nlp-lab/CRECIL` | `Apache-2.0` | Yes | No | Yes | `53.90 MB` | `77c64eacdc` |
| `kuangchujia_science_zh` | `Kuangchujia/kuangchujia-articles` | `CC-BY-4.0` | Yes | No | Yes | `1.50 MB` | `7e232d918f` |
| `rust_book_en` | `rust-lang/book` | `Apache-2.0 OR MIT` | Yes | No | Yes | `1.25 MB` | `5ea666b3c0` |
| `rust_book_zh` | `KaiserY/trpl-zh-cn` | `MIT` | Yes | No | Yes | `1.12 MB` | `aa04f4602a` |
| `vue_docs_en` | `vuejs/docs` | `CC-BY-4.0` | Yes | No | Yes | `0.97 MB` | `a0ba33254b` |
| `vue_docs_zh` | `vuejs-translations/docs-zh-cn` | `CC-BY-4.0` | Yes | No | Yes | `0.95 MB` | `0e52071675` |
| `react_docs_en` | `reactjs/react.dev` | `CC-BY-4.0` | Yes | No | Yes | `3.17 MB` | `3e0c3ae2e0` |
| `react_docs_zh` | `reactjs/zh-hans.react.dev` | `CC-BY-4.0` | Yes | No | Yes | `2.98 MB` | `ad852d85ca` |
| `prompt_guide_bilingual` | `dair-ai/Prompt-Engineering-Guide` | `MIT` | Yes | No | Yes | `1.11 MB` | `2ed6502a02` |
| `k8s_concepts_bilingual` | `kubernetes/website` | `CC-BY-4.0` | Yes | No | Yes | `7.27 MB` | `87640b60f2` |
| `repo_authored_bilingual` | `m14/original_authored_prose.py` | `MIT` (repo-authored) | Yes | No | Yes | `0.05 MB` | tracked in Git |

**ShareAlike Policy Note:** Sources marked `ShareAlike = Yes` (`CC-BY-SA-3.0/4.0`: UD treebanks, CMRC2018, SQuAD Wikipedia passages) are commercially usable with attribution, and any redistributed derivative *corpus* incorporating them carries ShareAlike obligations; if strict SA-free commercial weights are desired in future external production runs, the pipeline's per-source `share_alike` metadata flag allows filtering strictly to `share_alike = False` (`CC0`, `MIT`, `Apache-2.0`, `CC-BY-4.0`).

---

## 3. Audited & Explicitly Rejected Sources (Compliance Proof)

Six candidate repositories were audited via `api.github.com/repos/.../license` and **rejected before download** due to Non-Commercial (`NC`) or All-Rights-Reserved terms:

| Candidate Repository | Detected License | Reason Rejected |
|---|---|---|
| `UniversalDependencies/UD_English-GUM` | `CC-BY-NC-SA-4.0` | Non-Commercial (`NC`) restriction |
| `UniversalDependencies/UD_English-Lines` | `CC-BY-NC-SA-4.0` | Non-Commercial (`NC`) restriction |
| `nlpdata/c3` | Non-commercial research only | Explicitly prohibits commercial use |
| `progit/progit2` + `progit/progit2-zh` | `CC-BY-NC-SA-3.0` | Non-Commercial (`NC`) restriction |
| `javascript-tutorial/en.javascript.info` + `zh` | All rights reserved | Read-only without explicit owner permission |
| `datawhalechina/pumpkin-book` | `CC-BY-NC-SA-4.0` | Non-Commercial (`NC`) restriction |

---

## 4. Cleaning, Deduplication, Decontamination & Document-Group Split Audit

| Hygiene Gate | Verified Count / Status |
|---|---|
| Raw extracted passages | `91,260` |
| Dropped: exact SHA-256 duplicates | `418` |
| Dropped: near-duplicates (normalized 80-char signature) | `7,535` |
| Dropped: length filter (`<35` or `>3500` chars) | `19` |
| Dropped: non-bilingual / boilerplate | `6` |
| **Dropped: benchmark decontamination hits** (checked against ALL frozen Stage 1 + Stage 2 + Phase 5 + 8Q Practical texts) | **`1` caught & removed (`0` residual overlap)** |
| **Cross-split `doc_group` overlap** (including paired EN↔ZH parallel documents!) | **`0` (100% disjoint)** |
| Markdown code-fence / HTML / frontmatter stripping | Active on all `.md/.mdx` sources (code-heavy blocks `>6%` `{ } [ ] ; = < >` dropped) |

### Split Manifest & Domain Balance (`S2-12K` Verified Tokens)

| Split | Docs | Unique Doc Groups | Verified Chars | Verified `S2-12K` Tokens | File SHA-256 (prefix) |
|---|---:|---:|---:|---:|---|
| `train` | `37,871` | `19,195` | `13,976,662` | **`6,987,380`** (`39.56% ZH`, `51.86% EN`, `8.58% Mixed`) | `09f12df40c9788db` |
| `val` | `4,578` | `1,457` | `1,843,976` | **`850,500`** | `0500e4acd3a9877d` |
| `test` | `4,969` | `1,409` | `2,177,347` | **`970,974`** | `ebff4ea66a1e9cc1` |
| **Total** | **`47,418`** | **`22,061`** | **`17,997,985`** | **`8,808,854`** | — |

**Train Domain Mix (96%+ General-Domain Natural Prose):** `encyclopedic_qa` (`11,528` docs), `daily_sentences_zh` (`9,184`), `daily_sentences_en` (`4,158`), `daily_bilingual_parallel` (`3,064`), `quantitative_prose` (`2,967`), `conversational_dialogue` (`1,240`), `news_encyclopedic` (`1,218`), `bilingual_parallel_mixed` (`1,118`), `general_daily_web_news` (`995`), `popular_science_astronomy` (`605`), `explanatory_docs/book/systems/ai_prose` (`1,335` combined), `spoken_travel_qa` (`356`), `daily_essay_narrative` (`55`), `authored_general_code_switch` (`48`).

---

## 5. Frozen Stage 2 Independent Acceptance Benchmark (`m14_stage2_acceptance_v1.json`)

Frozen **before** corpus build, tokenizer training, or model training (`SHA-256: 24c2972e308dc4d0...`):
- **Part A — Independent Stage 2 Bilingual Language Generalization (`120` unique records = `110` Cloze probes + `30` RepGeo probes; `20` dual in `S2_C`, `10` rep-only in `S2_E`; `110 + 30 - 20 = 120`):**
  - `S2_A_lex_zh` (`20`), `S2_B_lex_en` (`20`), `S2_C_polysemy_bilingual` (`20` dual cloze+rep), `S2_D_semantics_causality` (`20`), `S2_E_bilingual_code_switch` (`10` rep-only ZH↔EN + `10` cloze), `S2_F_symbol_numeric_prose` (`20` natural prose with `T5_MATH_SYMBOLS`).
- **Part B — Multi-Metric Representation Quality Suite:** `15` bilingual paraphrase/retrieval triplets (`ZH-ZH`, `EN-EN`, `ZH-EN`) + `20` bilingual sentences across 4 semantic topics for isotropy, effective rank, cosine margin, Retrieval@1/MRR, and leave-one-out kNN cluster accuracy.
- **Part C — Independent Fresh Structured Reasoning Tests (`24` items):** `4` ratio (`ZH`/`EN`), `4` ratio-vs-time/division disambiguation, `4` entity-swap coreference pairs, `4` percentage/currency/unit conversions, `4` arithmetic/rate/average/geometry, `4` missing-information abstention tests.

---

## 6. External GPU Expansion Recipe for Full `50M–150M` Token Scale

When executing on an external GPU host with unblocked internet egress, extending this verified `8.81M`-token base to `50M–150M` tokens requires only 3 strictly licensed additions fed through the exact same `stage4_fetch_and_build_corpus.py` dedup + decontamination + `doc_group` split pipeline:
1. **Chinese & English Wikipedia (`CC-BY-SA-4.0`)**: `zhwiki-latest` + `enwiki-latest` (`~60M` ZH + `~60M` EN tokens after stripping templates/tables).
2. **Permissive SA-Free Alternative (if strict MIT/CC0/CC-BY required)**: Project Gutenberg Public Domain English books + OpenStax `CC-BY-4.0` STEM/humanities textbooks + CC-BY / MIT Chinese open encyclopedic/literary collections + `OPUS` / `UN Parallel Corpus` (`~25M` ZH + `~25M` EN + `~10M` parallel).
3. **Invariant Check**: Re-run decontamination against `m14_lang_gen_benchmark_v1`, `m14_acceptance_suite_v1`, `m14_stage2_acceptance_v1`, and `phase5_independent_symbol_rel_test` before training.
