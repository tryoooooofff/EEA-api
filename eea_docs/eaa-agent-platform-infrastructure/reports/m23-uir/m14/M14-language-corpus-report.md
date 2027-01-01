# M14 Stage 1 — Bilingual Language Foundation Corpus Report

- **Date**: 2026-11-28 (UTC)
- **Builder & Provenance Artifacts**:
  - `training/nla/m23-uir/m14/fetch_open_corpora.py`
  - `training/nla/m23-uir/m14/original_authored_prose.py`
  - `training/nla/m23-uir/m14/build_corpus.py`
  - `training/nla/m23-uir/m14/artifacts/external_sources_manifest.json`
  - `training/nla/m23-uir/m14/artifacts/corpus_audit.json`
- **Tokenizer Used for All Token Counts**: Frozen E5 `T5_symbol_preserving` (`vocab_size = 2,172`, SHA-256 `bae4e5c9...`) via `encode_m13_rel(..., use_rel_grounding=True, symbol_preserving=True)`. All counts below are **actual E5 token counts**, never row counts.

---

## 1. Executive Summary

- **Total Deduplicated E5 Tokens**: **`1,067,883`** across **`7,996` multi-sentence segments** and **`2,628` distinct documents** (exceeding the `>= 250,000` pilot floor by **4.27×** and reaching the `1M+` target).
- **Language Balance (by actual E5 tokens)**:
  - **Chinese (`zh`)**: `475,847` tokens (**`44.56%`**)
  - **English (`en`)**: `468,161` tokens (**`43.84%`**)
  - **Mixed (`zh + en` parallel & code-switched)**: `123,875` tokens (**`11.60%`**)
- **Strict Provenance Separation**:
  - **External verified open-license real human corpora (`external_open_license`)**: `1,053,199` E5 tokens (**`98.62%`**)
  - **Original Agent-authored prose (`original_agent_authored`, zero template inflation)**: `14,684` E5 tokens (**`1.38%`**)
  - **M13 Task Data**: `0` tokens in the language foundation corpus (strictly separated; M13 task data is introduced ONLY as explicit controlled replay in `E2` / `E3` / `E4`).
- **License Hygiene**: Every external repository's `LICENSE`/`LICENCE` file was inspected programmatically via GitHub API before download. Non-commercial (`CC-BY-NC-SA`) treebanks (`UD_English-GUM`, `UD_Chinese-Beginner`) were **explicitly rejected and excluded**.

---

## 2. Verified Sources, Licenses & Provenance Breakdown

| Source ID | Source Type | Verified License | Language | Segments | Actual E5 Tokens | Share | Genres Covered |
|---|---|---|---|---:|---:|---:|---|
| `cmrc2018` (`ymcui/cmrc2018`) | `external_open_license` | `CC-BY-SA-4.0` | `zh` | 2,037 | 285,631 | 26.75% | Encyclopedic, Science, History/Geo, Society |
| `ud_en_ewt` (`UD_English-EWT`) | `external_open_license` | `CC-BY-SA-4.0` | `en` | 1,627 | 224,192 | 20.99% | Daily life, Conversation/Q&A, Workplace emails, Reviews, Blogs |
| `squad_v11` (`SQuAD-explorer`, 490 articles) | `external_open_license` | `CC-BY-SA-4.0` (Wiki) / `MIT` | `en` | 1,609 | 215,280 | 20.16% | Encyclopedic, Science, History/Geo, Society |
| `ud_zh_gsdsimp` (`UD_Chinese-GSDSimp`) | `external_open_license` | `CC-BY-SA-4.0` | `zh` | 1,328 | 170,218 | 15.94% | News, Society, General prose |
| `ud_pud_parallel_bilingual` (`UD_EN+ZH-PUD`) | `external_open_license` | `CC-BY-SA-3.0` | `mixed` | 937 | 117,821 | 11.03% | Parallel EN↔ZH News & Encyclopedic |
| `gsm8k_train_only` (`openai/grade-school-math`, train ONLY) | `external_open_license` | `MIT` | `en` | 200 | 25,097 | 2.35% | Explanatory quantitative prose (`<<...>>` & `####` stripped) |
| `ud_zh_cfl` (`UD_Chinese-CFL`) | `external_open_license` | `CC-BY-SA-4.0` | `zh` | 131 | 14,960 | 1.40% | Everyday Chinese narratives / essays |
| `original_agent_authored` (70 hand-written docs) | `original_agent_authored` | `CC0-1.0` | `zh`/`en`/`mixed` | 127 | 14,684 | 1.38% | Code-switching, Dialogue, Procedural, Polysemy, Stories |
| **Total Deduplicated Corpus** | | | **All** | **7,996** | **1,067,883** | **100.00%** | **All 12 genres covered** |

---

## 3. Deduplication, Eval Isolation & Document-Level Splits

### 3.1 Cleaning & Two-Stage Deduplication
1. **Normalization**: Unicode NFKC normalization, whitespace canonicalization, removal of raw GSM8K calculator markup (`<<...>>`, `####`), sentence-boundary chunking into coherent multi-sentence passages (`14` to `208` E5 tokens per segment).
2. **Historical Eval & Practical Blocklist Guard**: Checked every candidate against all prompts from Phase 5 60Q, Bench B/C, and Recovered User Practical 8Q (`0` matches found; `0` dropped).
3. **Exact + Near-Duplicate Removal**:
   - Raw candidates: `8,011` segments (`1,070,074` E5 tokens)
   - Dropped exact normalized SHA-256 duplicates: `9`
   - Dropped near-duplicates (character 5-gram Jaccard `>= 0.70`): `6`
   - Kept unique segments: **`7,996` (`1,067,883` E5 tokens)**

### 3.2 Document-Level Train / Val / Test Split

Splits were assigned deterministically via `SHA-256(source_id :: doc_id) % 1000` (`0..59 -> val`, `60..119 -> test`, `120..999 -> train`), guaranteeing **zero shared articles/documents across splits**:

| Split | Segments | Distinct Docs | Actual E5 Tokens | UTF-8 Byte Tokens | File Size (bytes) | SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| `train` | 6,909 | 2,281 | **922,490** | 274,103 | 3,799,620 | `3c8a35a34df111d0e51cc86091fc79a557b93d2aca26166854b4a4daadfe2d48` |
| `val` | 497 | 159 | **66,105** | 23,410 | 262,629 | `0b9214d32eacc525e5d462b717033750cf62750f97d0ed4b37da09fa39a43e5b` |
| `test` | 590 | 188 | **79,288** | 22,775 | 328,182 | `00d70c68b018c8bf95f1a7bb62a344785ed60d122611cf247763fef682112eca` |
| **Cross-split document overlap** | | **0** | | | | Verified by assertion |

---

## 4. Genre Coverage (All 12 Target Categories)

| Genre | Actual E5 Tokens | Corpus Share |
|---|---:|---:|
| `encyclopedic` | 352,679 | 33.03% |
| `society_news` | 308,074 | 28.85% |
| `history_geography` | 123,582 | 11.57% |
| `story_narrative` | 67,603 | 6.33% |
| `daily_life` | 50,250 | 4.71% |
| `academic_science` | 47,609 | 4.46% |
| `workplace_planning` | 43,812 | 4.10% |
| `conversation` | 43,747 | 4.10% |
| `explanatory_quantitative` | 26,671 | 2.50% |
| `lexical_polysemy` | 1,713 | 0.16% |
| `procedural_howto` | 1,318 | 0.12% |
| `technical_instruction` | 825 | 0.08% |

---

## 5. E5 Tokenizer Fragmentation & Lexical Coverage Audit

### 5.1 Critical Finding: UTF-8 Byte Fallback & Subword Fragmentation on Frozen `T5_symbol_preserving` (`2,172` vocab)

| Language Subset | Actual E5 Tokens | UTF-8 Byte-Fallback Tokens (`<b_XX>`) | Byte-Fallback Rate |
|---|---:|---:|---:|
| Chinese (`zh`) | 475,847 | 268,616 | **56.45%** |
| Mixed (`zh + en`) | 123,875 | 50,430 | **40.71%** |
| English (`en`) | 468,161 | 1,242 | **0.26%** |
| **Overall Corpus** | **1,067,883** | **320,288** | **29.99%** |

- **E5 Vocabulary Utilization**: **`1,719 / 2,172` (`79.14%`)** unique E5 tokens observed in the corpus (`1,406` tokens appearing `>= 10` times; `974` tokens appearing `>= 50` times).
- **Direct Engineering Consequence for Stage 3 (MLM Masking)**: Because `56.45%` of Chinese tokens are 3-token UTF-8 byte triplets (`<b_eX><b_80..bf><b_80..bf>`), naive single-token random masking would allow the model to exploit trivial UTF-8 byte grammar. Stage 3 therefore groups complete UTF-8 byte triplets as atomic character units AND masks whole Chinese words / whole English subword chains during span masking (`zh_word_span`, `en_subword`, `contiguous_span`).
- **Direct Evidence for M14 Stage 2 (Tokenizer Expansion)**: Because `T5_symbol_preserving` was built exclusively from M13 math text, over half of general Simplified Chinese characters fall back to 3 UTF-8 bytes, tripling effective Chinese sequence length and compressing context capacity. Expanding the bilingual vocabulary in M14 Stage 2 (while preserving all `T5_MATH_SYMBOLS` and byte fallback) is strongly justified by this measurement.

### 5.2 Lexical & Semantic Phenomenon Audit (Exact Occurrence Counts)

| Category | Sample Audited Words (Exact Corpus Counts) |
|---|---|
| ZH Function & Discourse | `因为`(141), `所以`(108), `但是`(135), `虽然`(86), `如果`(70), `没有`(158), `不是`(75), `已经`(89), `所有`(99), `部分`(179) |
| ZH Antonym & Polarity | `增加`(58), `减少`(29), `上升`(16), `下降`(20), `超过`(43), `低于`(7), `提前`(10), `不足`(14), `扩大`(9), `充足`(4), `涨价`(2), `降价`(1), `推迟`(1) |
| ZH Polysemy | `开`(553), `打`(162), `工作`(155), `发展`(104), `关系`(65), `结果`(40), `意思`(25), `表面`(16) |
| EN Function & Discourse | `if`(521), `after`(278), `because`(190), `before`(146), `both`(125), `every`(125), `however`(119), `several`(96), `although`(65), `therefore`(42), `unless`(19), `neither`(14) |
| EN Antonym & Polarity | `more`(372), `less`(60), `higher`(42), `lower`(32), `increase`(29), `decrease`(4), `rise`(19), `fall`(27), `gain`(12), `loss`(29) |
| EN Polysemy | `order`(106), `right`(91), `light`(62), `change`(62), `bank`(36), `fair`(30), `charge`(28), `spring`(18), `scale`(17), `match`(11) |
| Bilingual Daily/Science | ZH: `时间`(135), `历史`(92), `科学`(85), `朋友`(63), `交通`(44), `平均`(30), `温度`(17), `比例`(14), `价格`(14), `天气`(13), `概率`(3); EN: `system`(119), `school`(87), `water`(86), `family`(83), `energy`(65), `market`(54), `average`(41), `percent`(35), `weather`(23), `distance`(19), `probability`(3) |

*Honest limitation noted*: While general discourse, polysemy, and core content words are richly represented, specific commercial/probabilistic terms (`涨价`, `降价`, `推迟`, `decrease`, `probability`) still have low single-digit raw counts in this Stage 1 open-license snapshot — highlighting clear lexical targets for Stage 2 corpus expansion.
