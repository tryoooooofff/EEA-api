# NLA M15.16.2.13 — Route B (`1.054B -> ~2.0B` Tokens) Source Evaluation Proposal

**Status**: PROPOSAL ONLY — **NOT** executed and **NOT** mixed into the frozen M15.16.2.13 (`1,054,008,355` tokens) Route A corpus. Route A Kaggle reliability and preflight remain Priority 1.

**Core Legal Principle**: A Hugging Face repository's dataset card license (e.g., `ODC-By 1.0`, `CC BY 4.0`, or custom community license) governs the curator's **database compilation, metadata, and filtering annotations** — it does **not** automatically clear copyright, database rights, or publisher Terms of Use in the underlying third-party crawled web pages. Every Route B candidate below is evaluated separately across five dimensions: (1) dataset/repo license, (2) underlying content terms, (3) access/gating agreements, (4) overlap & contamination risk against M15.16.2.13 and heldout evals, and (5) linguistic/mathematical quality for the `95,378,688`-param (`V=32,768`) bilingual foundation model.

---

## 1. Candidate-by-Candidate Evaluation

### 1.1 `HuggingFaceFW/fineweb-edu` (English Educational Web)
- **Scale & Origin**: ~`1.3T` tokens (`3.497B` rows, `~9.65 TB` Parquet; `score >= 3`, filtered from `FineWeb` across 96+ Common Crawl snapshots 2013–2025 via a Llama-3-70B-Instruct educational classifier; also `fineweb-edu-score-2` at `5.4T` tokens).
- **Dataset-Level License**: `ODC-By v1.0` (Open Data Commons Attribution License) — permits commercial use with attribution at the database level.
- **Underlying Content Terms**: **Subject to Common Crawl Terms of Use (`commoncrawl.org/terms-of-use`) and underlying third-party copyrights.** Common Crawl's ToU explicitly states that Common Crawl makes no warranties regarding third-party rights and requires users to *"RESPECT THE COPYRIGHTS AND OTHER APPLICABLE RIGHTS OF THIRD PARTIES IN AND TO THE MATERIAL CONTAINED THEREIN"*, shifting copyright, TDM opt-out (`robots.txt` / Common Crawl Opt-Out Registry), privacy, and defamation compliance to the downstream AI trainer.
- **Access / Gating**: Public Hugging Face Parquet repository (`HuggingFaceFW/fineweb-edu`); no manual click-through form on HF, though full download requires HF Hub access (blocked in the current Arena sandbox allowlist; must run on Kaggle or an authorized build host).
- **Overlap & Contamination Risk**:
  - **Eval leakage**: The FineWeb-Edu dataset card explicitly warns it is **not deduplicated against LLM evaluation benchmarks** (MMLU, ARC, OpenBookQA, GSM8K, etc.). Strict 13-gram + normalized SHA-256 blocklist filtering against all EEA heldout/sealed/blind/val/SFT splits is mandatory.
  - **Corpus overlap**: Contains public technical/doc pages (`docs.python.org`, MDN, Kubernetes, Wikipedia-adjacent educational pages) that overlap with M15.16.2.13's `mdn_full`, `k8s_docs`, `cpython_docs`, etc., requiring cross-corpus exact + SimHash LSH dedup seeded by M15.16.2.13 shards `000..106`.
- **Quality & Fit (`0.1B` Bilingual LM)**: High signal-to-noise English STEM, textbook, and explanatory prose; shown to improve MMLU/ARC/OpenBookQA scaling efficiency. **English-only**.
- **Verdict**: **RECOMMENDED WITH LEGAL SIGN-OFF & STRICT DEDUP/DECONTAM** (`~450M–550M` tokens from `sample/10BT` or `v1.4.0` shards, filtered for score `>= 3.5` and scrubbed against eval/M15.16.2.13).

### 1.2 `open-web-math/open-web-math` (English Mathematical Web)
- **Scale & Origin**: `14.7B` tokens (`6,315,233` documents, `27.4 GB` compressed Parquet) extracted from 200B+ Common Crawl HTML pages (2013–2023) using FastText EN, Proof-Pile KenLM perplexity, `MathScore`, SimHash dedup, and LaTeX-preserving HTML extraction.
- **Dataset-Level License**: `ODC-By v1.0`.
- **Underlying Content Terms**: The dataset card states explicitly: *"users should also abide by the CommonCrawl ToU ... We do not alter the license of any of the underlying data."* Underlying pages span 130k+ domains (StackExchange/MathOverflow/arXiv-adjacent HTML, university course notes, forums, blogs), carrying heterogeneous third-party licenses (e.g., CC-BY-SA on StackExchange, individual copyright on blogs/textbooks) and Common Crawl ToU obligations.
- **Access / Gating**: Public Hugging Face Parquet repository (`open-web-math/open-web-math`); no gated form, requires HF access outside the Arena sandbox.
- **Overlap & Contamination Risk**:
  - **High eval overlap risk**: Math forums and competition blogs frequently quote GSM8K, MATH (`hendrycks/math`), AMC/AIME, SVAMP, and DeepMind problems. Mandatory 13-gram + normalized-question blocklisting against all EEA eval/SFT splits and M15.16.2.13 `aqua`/`svamp`/`mathlib4` docs.
- **Quality & Fit (`0.1B` Bilingual LM)**: Very high density of real human LaTeX derivations, proofs, and worked math/physics/CS problems; directly complements M15.16.2.13's formal (`mathlib4`, `metamath`) and synthetic math without increasing synthetic share. **English-only** (plus math symbols).
- **Verdict**: **RECOMMENDED WITH LEGAL SIGN-OFF & STRICT BENCHMARK SCRUBBING** (`~250M–300M` tokens, keeping high `MathScore` documents and dropping non-permissive or contest-eval domains).

### 1.3 Chinese Candidate Sources (Evaluated Individually)

#### A. `BAAI/CCI3-HQ` (and `BAAI/CCI3-Data`)
- **Scale & Origin**: `~500 GB` high-quality Chinese subset (`CCI3-HQ`) filtered from `1 TB` `CCI3-Data` (`Chinese Corpora Internet 3.0`) via a two-stage hybrid pipeline using Qwen2-72B-Instruct annotations distilled into a 0.5B quality classifier (arXiv:2410.18505). Outperformed `CCI3.0`, `SkyPile`, and `WanJuan-v1` on 10 zero-shot Chinese benchmarks at 0.5B scale (100B tokens).
- **Dataset-Level License & Gating Agreement**: **GATED REPOSITORY** on Hugging Face (`BAAI/CCI3-HQ` & `BAAI/CCI3-Data`) and BAAI DataHub. Requires logging in, accepting the **BAAI CCI 3.0 Usage Agreement** (prohibiting harm to human subjects, restricting redistribution/compliance), and on BAAI DataHub requires registration + questionnaire before download. It does **not** carry a simple permissive OSI/ODC-By badge on HF.
- **Underlying Content Terms**: Sourced from Chinese internet web pages (`2024` and earlier); BAAI does not transfer third-party website copyrights, and downstream commercial/model-release obligations depend on BAAI's custom Usage Agreement + underlying Chinese copyright compliance.
- **Overlap & Quality**: Strong modern Chinese educational/encyclopedic/technical prose (high score >= 3.0); low overlap with M15.16.2.13's repo-heavy Chinese docs (`pingcap`, `doocs`, `mdn_zh`, `d2l_zh`), though benchmark contamination (`CMRC2018`, `C-Eval`, `CMMLU`) must be scrubbed.
- **Verdict**: **HIGHEST QUALITY CHINESE OPTION, BUT GATED / CUSTOM TERMS** — requires user review and explicit acceptance of BAAI's gated Usage Agreement (and HF token) before any automated download.

#### B. `HuggingFaceFW/fineweb-2` — Mandarin Chinese (`cmn_Hani`) Subset
- **Scale & Origin**: `636,058,984` documents (`543.5B` words, `1.48 TB` disk compressed; `2.42 TB` UTF-8) from 96 Common Crawl snapshots (2013–2024), filtered with GlotLID + language-tuned thresholds (`configs/cmn_Hani.yml`) + global MinHash dedup + email/IP PII anonymization (`arXiv:2506.20920`).
- **Dataset-Level License**: `ODC-By v1.0` (consistent with `FineWeb-Edu` and `OpenWebMath`); processing code is `Apache-2.0`.
- **Underlying Content Terms**: Subject to **Common Crawl Terms of Use** and third-party website copyrights (identical legal posture to `FineWeb-Edu`).
- **Access / Gating**: Public Hugging Face Parquet repository (`HuggingFaceFW/fineweb-2`, subset `cmn_Hani`); non-gated, no questionnaire. Note `FineWeb2` includes a small `test` split per language that must be excluded.
- **Overlap & Quality**: Uniformly deduplicated per-language via MinHash (`minhash_cluster_size` metadata allows preferring non-duplicate or moderately-clustered pages), but **lacks an educational-quality classifier** out of the box (unlike `FineWeb-Edu` or `CCI3-HQ`), so applying an educational/perplexity filter or scoring (`CCI3-HQ` classifier / length + CJK density heuristics) is recommended when subsampling `~200M–250M` tokens.
- **Verdict**: **BEST UNGATED / LICENSE-CONSISTENT CHINESE OPTION** (`ODC-By 1.0`, matching `FineWeb-Edu` & `OpenWebMath`), provided we apply quality filtering and exclude its `test` split.

#### C. `Skywork/SkyPile-150B`
- **Scale & Origin**: `~150B` tokens (`233M` Chinese web pages, `~620 GB` plain text JSONL) filtered with rules, FastText, BERT quality/safety classifiers, and deduplication.
- **Dataset-Level License**: Dual-referenced **Skywork Community License + Apache-2.0** (commercial use permitted subject to Skywork Community License restrictions on harmful/illegal use and compliance).
- **Underlying Content Terms**: Built from Chinese public web pages; Skywork explicitly disclaims warranties and warns residual PII (emails, phones, IPs) and toxic/biased text remain, requiring user-side filtering and compliance with Chinese/local web copyright rules.
- **Access / Gating**: Public Hugging Face repo (`Skywork/SkyPile-150B`), non-gated.
- **Quality**: Solid general Chinese web prose, though `CCI3-HQ` outperformed `SkyPile-150B` on 10 zero-shot benchmarks in BAAI's controlled 0.5B/100B-token ablation (`arXiv:2410.18505`).
- **Verdict**: **SECONDARY CHINESE FALLBACK** — viable if gated `CCI3-HQ` is declined and an extra non-Common-Crawl Chinese web source is desired, subject to Skywork Community License review.

#### D. `opendatalab/WanJuan1.0` (Text Subset)
- **Scale & Origin**: `>500M` text documents (`>1 TB`), spanning web pages, encyclopedias, books, patents, textbooks, and exam questions.
- **Dataset-Level License**: Repository card states **`CC BY 4.0`**, **explicitly adding**: *"some subsets of this dataset may be subject to other agreements. Before using a specific subset, please be sure to read the relevant agreement carefully"*.
- **Underlying Content Terms & Contamination Risk**: **ELEVATED RISK.** Unlike pure web crawls, `WanJuan1.0` explicitly bundles **books, patents, textbooks, and exam questions** (`exam` subsets create direct math/Chinese benchmark leakage risks, and scanned/scraped books/textbooks carry higher third-party copyright risk than general web snippets).
- **Access / Gating**: Hosted on OpenDataLab (`opendatalab.org.cn/WanJuan1.0`), requiring OpenDataLab account/terms acceptance; less frictionless than HF Parquet.
- **Verdict**: **NOT RECOMMENDED FOR ROUTE B** unless restricted strictly to non-book/non-exam subsets after subset-level rights audit.

---

## 2. Comparative Summary Table

| Source | Dataset License | Underlying Content Terms | Access / Gating | Overlap & Leakage Risk | Quality for `0.1B` Bilingual LM | Recommendation |
|---|---|---|---|---|---|---|
| `HuggingFaceFW/fineweb-edu` | `ODC-By 1.0` | Common Crawl ToU + 3rd-party web copyrights | Public HF Parquet (needs HF net) | High benchmark risk (not decontaminated vs MMLU/ARC); overlaps EN docs | Very high STEM/educational EN prose | **Include (~450–500M tok)** after legal sign-off & decontam |
| `open-web-math/open-web-math` | `ODC-By 1.0` | Common Crawl ToU + 3rd-party web copyrights (130k domains) | Public HF Parquet (needs HF net) | High math eval risk (GSM8K/MATH/AIME on blogs/forums) | Very high real LaTeX math/physics/CS | **Include (~250–300M tok)** after legal sign-off & decontam |
| `BAAI/CCI3-HQ` | Custom BAAI Usage Agreement (gated) | Chinese web copyrights; BAAI non-harm / usage terms | **Gated** (HF click-through + DataHub survey) | Moderate eval risk (`CMRC`/`C-Eval`/`CMMLU`); low overlap w/ M13 repos | Best-in-class ZH quality (Qwen2-72B distilled filter) | **Optional #1 ZH (~200–250M tok)** if user accepts BAAI terms |
| `HuggingFaceFW/fineweb-2` (`cmn_Hani`) | `ODC-By 1.0` | Common Crawl ToU + 3rd-party web copyrights | Public HF Parquet (exclude `test` split) | Moderate eval risk; must filter quality & exclude `test` | Good broad ZH web; needs quality sub-filter | **Default Ungated ZH (~200–250M tok)** |
| `Skywork/SkyPile-150B` | Skywork Community License + Apache-2.0 | Chinese public web copyrights; residual PII noted | Public HF JSONL | Moderate eval risk; general web noise | Good ZH web, trails `CCI3-HQ` in 0.5B ablations | **Fallback ZH** only if needed |
| `opendatalab/WanJuan1.0` (Text) | `CC BY 4.0` + per-subset agreements | Includes **books, textbooks, patents, exams** | OpenDataLab login | **High** (exam questions + books) | Mixed; high legal/leakage exposure | **Exclude** from initial Route B |

---

## 3. Proposed Route B Target Mix (`1.054B -> ~2.05B` Tokens)

If Route A preflight succeeds on Kaggle and the user approves Route B expansion (plus legal acceptance of `ODC-By 1.0` + Common Crawl ToU and optional BAAI gated terms):

1. **Frozen Route A Core (Preserved)**: `1,054,008,355` tokens (`83.48%` real permissive GitHub/benchmark text, `16.52%` verified synthetic/agent-authored; `~25.4%` ZH+Bilingual).
2. **Route B Addition (`+1.00B` new deduplicated tokens)**:
   - **`FineWeb-Edu` (`score >= 3.5` subsample)**: `+500M` tokens (`en`, educational STEM/general prose).
   - **`OpenWebMath` (filtered & decontaminated)**: `+250M` tokens (`en`, real LaTeX mathematics & quantitative reasoning).
   - **Chinese Web (`BAAI/CCI3-HQ` if gated terms accepted, else `FineWeb2 cmn_Hani` + quality filter)**: `+250M` tokens (`zh`, modern encyclopedic/educational/general prose).
3. **Resulting `~2.05B` Token Corpus Profile**:
   - **Synthetic share drops from `16.52%` -> `~8.5%`** (`91.5%` real human text).
   - **Chinese + Bilingual share stays ~`25.2%`** (`~518M` tokens, preserving bilingual balance for `nla_bilingual_spm32k.model`).
   - **Mandatory Processing Gate**: Stream through the exact same M15.16.2.13 4-layer pipeline seeded by Route A shards `000..106` (exact blake2b, 64-bit SimHash LSH Hamming `<= 3`, full 13-gram + SHA eval/val/SFT blocklist, PII scrubbing, zero `<unk>`/`<pad>`, and isolated `shards_val/`).

---

## 4. Sources Consulted
- `HuggingFaceFW/fineweb-edu` (`ODC-By 1.0`, Common Crawl ToU, benchmark leakage notice): [https://databazaar.io/datasets/05a9dc25-aec0-475b-aa49-30ba535a277e](https://databazaar.io/datasets/05a9dc25-aec0-475b-aa49-30ba535a277e), [https://zoda.zone/datasets/huggingfacefw--fineweb-edu/](https://zoda.zone/datasets/huggingfacefw--fineweb-edu/), [https://aiwiki.ai/wiki/fineweb_edu](https://aiwiki.ai/wiki/fineweb_edu)
- `open-web-math/open-web-math` (`ODC-By 1.0`, Common Crawl ToU, *"We do not alter the license of any of the underlying data"*): [https://huggingface.co/datasets/open-web-math/open-web-math](https://huggingface.co/datasets/open-web-math/open-web-math), [https://huggingface.co/datasets/open-web-math/open-web-math/blob/main/README.md](https://huggingface.co/datasets/open-web-math/open-web-math/blob/main/README.md), [https://arxiv.org/pdf/2310.06786](https://arxiv.org/pdf/2310.06786)
- Common Crawl Terms of Use & Opt-Out Registry: [https://commoncrawl.org/terms-of-use](https://commoncrawl.org/terms-of-use), [https://commoncrawl.org/blog/common-crawl-foundation-opt-out-registry](https://commoncrawl.org/blog/common-crawl-foundation-opt-out-registry)
- `BAAI/CCI3-HQ` & `BAAI/CCI3-Data` (gated HF access, BAAI Usage Agreement, arXiv:2410.18505): [https://huggingface.co/datasets/BAAI/CCI3-HQ/tree/main](https://huggingface.co/datasets/BAAI/CCI3-HQ/tree/main), [https://huggingface.co/datasets/BAAI/CCI3-Data](https://huggingface.co/datasets/BAAI/CCI3-Data), [https://arxiv.org/html/2410.18505](https://arxiv.org/html/2410.18505)
- `HuggingFaceFW/fineweb-2` (`cmn_Hani` `636M` docs / `543B` words, `ODC-By 1.0`, Common Crawl ToU): [https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/blob/main/README.md](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/blob/main/README.md), [https://github.com/huggingface/fineweb-2](https://github.com/huggingface/fineweb-2), [https://huggingface.co/datasets/ReactiveAI/fineweb-2-pol-latest/raw/main/README.md](https://huggingface.co/datasets/ReactiveAI/fineweb-2-pol-latest/raw/main/README.md)
- `Skywork/SkyPile-150B` (Skywork Community License + Apache-2.0): [https://huggingface.co/datasets/Skywork/SkyPile-150B/blob/main/README.md](https://huggingface.co/datasets/Skywork/SkyPile-150B/blob/main/README.md), [https://github.com/SkyworkAI/Skywork](https://github.com/SkyworkAI/Skywork)
- `opendatalab/WanJuan1.0` (`CC BY 4.0` + subset-level agreements, books/patents/exams): [https://github.com/opendatalab/WanJuan1.0](https://github.com/opendatalab/WanJuan1.0)
