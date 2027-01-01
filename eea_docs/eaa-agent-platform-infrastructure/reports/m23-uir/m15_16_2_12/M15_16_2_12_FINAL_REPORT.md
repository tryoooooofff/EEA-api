# NLA M15.16.2.12 Final Report — 0.1B Foundation Corpus, Tokenizer, 143.6K Math SFT & Kaggle Training Handoff

## 1. Executive Summary
- **Milestone Status**: **`PARTIALLY READY — DATA SHORTFALL`** (End-to-end engineering, license-verified data pipeline, frozen `V=32,768` lossless tokenizer, `143,638` SymPy-verified Math SFT examples, zero-leak contamination audit, `0.1B` RoPE+SwiGLU+Pre-RMSNorm model, 3-stage resumable CPU smoke test, `nbformat`-validated Kaggle notebook, `49/49` `SHA256SUMS`, GitHub Release, and clean-directory recovery are **100% completed and verified**; raw pretrain volume reached **`151,811,648` tokens** vs the `500M` pilot / `1.0B` minimum / `2.0B` main targets due to the sandbox outbound allowlist restricting downloads to `github.com`/`pypi.org` and blocking HuggingFace/FineWeb-Edu/OpenWebMath/CCI3-HQ dumps, plus a `12 GB` free-disk ceiling).
- **Branch & Commit**: `arena/1da1aa1e-eea` (`92e794e`, final report committed cleanly on top).
- **GitHub Release & Tag**: [`NLA-M15.16.2.12-Foundation-v1.0`](https://github.com/tryoooooofff/EEA/releases/tag/NLA-M15.16.2.12-Foundation-v1.0)
  - Note on Release binary attachments: Sandbox outbound proxy blocks `uploads.github.com` (`EOF`), while `api.github.com`, `github.com`, and `codeload.github.com` are permitted. Accordingly, the GitHub Release ships the immutable tag-archive (`https://codeload.github.com/tryoooooofff/EEA/tar.gz/refs/tags/NLA-M15.16.2.12-Foundation-v1.0`), including the frozen `V=32,768` tokenizer (`882 KB` directly in Git), all pipeline/training scripts, configs, Kaggle notebook, manifests, and `49`-entry `M15_16_2_12_SHA256SUMS`. Cell 2 of the Kaggle notebook supports **both** an attached Kaggle Dataset (`m15_16_2_12/`) and automatic tag-archive / deterministic pipeline recovery (`acquire -> generate_math_sft_and_synth -> clean_and_dedup -> shard_corpus -> sha256sum -c`).

---

## 2. Tokenized Corpus Summary (`180,326,673` Total Exact `uint16` Tokens, `0` `<unk>`)

| Split / Artifact | Documents / Examples | Exact Tokens | Shards / Files | Notes |
| --- | ---: | ---: | --- | --- |
| **Pretrain** (`shards_pretrain/`) | `205,816` docs | **`151,811,648`** | `16` (`train_shard_000..015.bin`) | `90.25%` real (`137,011,303`) / `9.75%` synthetic (`14,800,345`) |
| **Validation** (`shards_val/`) | `5,338` docs (`2.5%`) | **`3,981,071`** | `val_{all,math,zh,en,science_code_logic}.bin` | Stratified multi-domain held-out evaluation |
| **Math SFT** (`shards_sft/`) | `143,638` problems | **`24,533,954`** | `sft_tokens.bin` + `sft_index.npy` | Prompt-masked `assistant:` target supervision |
| **Combined Tokenized Total** | `354,792` items | **`180,326,673`** | `49` manifest-tracked files (`502.34 MB`) | `0` `<unk>` tokens; `0` eval leaks; `0` split overlaps |

### 2.1 Pretraining Domain & Language Breakdown (`151,811,648` Tokens)

| Domain | Tokens | Share | Language | Tokens | Share |
| --- | ---: | ---: | --- | ---: | ---: |
| `math` | `72,483,889` | `47.75%` | `en` | `121,707,095` | `80.17%` |
| `general` | `43,122,319` | `28.41%` | `zh` | `29,491,793` | `19.43%` |
| `science` | `23,076,437` | `15.20%` | `bilingual` | `585,594` | `0.39%` |
| `logic` | `6,091,518` | `4.01%` | `mixed` | `27,166` | `0.02%` |
| `code` | `5,286,976` | `3.48%` | — | — | — |
| `instruct` | `1,750,509` | `1.15%` | — | — | — |

### 2.2 Honest Gap Analysis vs M15.16.2.11 Pretraining Volume Targets

| Target Tier | Target Tokens | Actual Pretrain Tokens | Shortfall | Status |
| --- | ---: | ---: | ---: | --- |
| Pilot Target | `500,000,000` | `151,811,648` | `-348,188,352` (`30.4%`) | `SHORTFALL` |
| Minimum Handoff Target | `1,000,000,000` | `151,811,648` | `-848,188,352` (`15.2%`) | `SHORTFALL` |
| Main 20x Chinchilla Target | `2,000,000,000` | `151,811,648` | `-1,848,188,352` (`7.6%`) | `SHORTFALL` |

**Root Cause & Kaggle Resolution**: Outbound sandbox network access is restricted to `github.com`, `codeload.github.com`, `api.github.com`, `registry.npmjs.org`, `pypi.org`, and `files.pythonhosted.org`, preventing direct download of multi-billion-token web/math dumps (`FineWeb-Edu`, `OpenWebMath`, `CCI3-HQ`, `The Stack v2`). On Kaggle (unrestricted internet + `73 GB` working disk), users can either train immediately on the `151.81M` starter corpus + `143.6K` SFT, or stream/tokenize additional `FineWeb-Edu` / `OpenWebMath` / `CCI3-HQ` shards with the frozen `nla_bilingual_spm32k.model` to reach `1B–2B` tokens without touching the tokenizer or model architecture.

---

## 3. Source & License Governance + Quality Audit
- **Strict License Allowlist** (recorded in [`M15_16_2_12_SOURCE_AND_LICENSE_REGISTER.csv`](./M15_16_2_12_SOURCE_AND_LICENSE_REGISTER.csv)): Only verified permissive sources (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `PSF-2.0`, `CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `CC-BY-SA-2.5`) were ingested (`openai/grade-school-math` train-only, `google-deepmind/mathematics_dataset`, `leanprover-community/mathlib4`, `metamath/{set.mm,metamath-book}`, `digama0/mm0`, `sympy/sympy`, `d2l-ai/{d2l-zh,d2l-en}`, `scipy`, `astropy`, `scikit-learn`, `numpy`, `pandas`, `cpython`, `python-docs-zh-cn`, `kubernetes/website`, `mdn/{content,translated-content}`, `rajpurkar/SQuAD-explorer`, `ymcui/cmrc2018`, `UniversalDependencies`, `chinese-poetry/chinese-poetry` capped at `25 MB`, `rust-lang/{book,reference}`, `Z3Prover/z3`, `google/{BIG-bench,or-tools}`, etc.).
- **Explicitly Rejected Sources**: `openstax/osbooks-*`, `krahets/hello-algo`, `datawhalechina/{pumpkin-book,joyful-pandas}` (`CC-BY-NC-SA-4.0`); `AllenDowney/ThinkStats2`, `metamath/metamath-exe`, `digama0/mmj2` (`GPL-2.0/3.0`); `RunestoneInteractive/thinkcspy` (`GFDL-1.3`); and repos without verified licenses (`OFA-Sys/gsm8k-ScRel`, `Chenny0808/ape210k`, `QwenLM/Qwen2.5-Math`, `CLUEbenchmark/CLUE`, etc.).
- **Contamination, Dedup & Integrity Audit** ([`data_quality_audit.json`](./data_quality_audit.json) & [`M15_16_2_12_DATA_QUALITY_REPORT.md`](./M15_16_2_12_DATA_QUALITY_REPORT.md)):
  - **Eval Leakage**: **`0`** exact or 13-gram leaks across `pretrain`, `val`, and `sft` against **`5,431`** evaluation hashes / **`17,015`** 13-grams (`GSM8K test`, `MathGen620`, `M15.16.2.{9,10,11}` eval sets, `M23` eval sets).
  - **Cross-Split Overlap**: **`0`** overlaps between `pretrain`, `val`, and `sft` (`7,473` GSM8K train items isolated from `pretrain` into `sft`).
  - **Deduplication & Noise Filtering**: Removed `12,264` exact duplicates, `4,590` SimHash near-duplicates, `20,077` excess classical poetry records (`25 MB` cap), `2,211` minified single-line files, `1,358` short docs, and `51` low-alphanumeric docs.
  - **SFT Verification**: `1000/1000` sampled SFT records pass schema/format checks (`330/330` compositional SymPy answer parses valid); `16/16` pretrain `.bin` shards pass size/dtype/`< 32768` token-ID checks.

---

## 4. Frozen `V=32,768` Bilingual Symbol-Preserving Tokenizer
- **Artifact**: `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_12/tokenizer/nla_bilingual_spm32k.model` (tracked directly in Git + tag-archive)
- **SHA-256**: `0ab21315b665b0847197dd08c248d445795d3495bd7b4e1913cae7d646dfe013`
- **Verification Metrics** (`tokenizer/tokenizer_audit.json`):
  - `vocab_size`: **`32,768`** (`<pad>=0` .. `<e_sft>=24` exact; `63` atomic math/unit symbols; `split_digits=True`; `byte_fallback=True`)
  - `val_roundtrip_exact_rate`: **`1.0000`** (`100%` lossless)
  - `val_unk_rate`: **`0.0000`** (`0` `<unk>` tokens across the entire `180.33M`-token corpus)
  - `val_bytes_per_token`: **`2.737`**

---

## 5. `0.1B` Foundation Model & 3-Stage Resumable CPU Smoke Verification
- **Architecture** (`scripts/nla_foundation_model.py`, `configs/model_01b_exact104m.yaml`):
  - Causal Decoder-only Transformer (`n_layers=14`, `d_model=768`, `n_heads=12`, `head_dim=64`, `d_ff=1152` SwiGLU, Pre-RMSNorm, RoPE `base=10000`, tied SentencePiece embeddings, optional Stage-0 `num_aux_head`).
  - **Exact Unique Parameters**: **`95,378,688`** (`25,165,824` tied embedding + `70,210,560` layers + `768` norm + `1,536` `num_aux_head`; `104.20M` total with downstream NLA verification heads; `d_ff=2048` variant `124.28M` also provided in `configs/model_01b_dff2048.yaml`).
- **Trainer Hardening & CPU Smoke Results** ([`cpu_smoke_verification.json`](./cpu_smoke_verification.json)):
  - Supports dynamic CUDA/BF16/FP16/FP32 + `DataParallel` multi-GPU detection, gradient checkpointing, `--max-minutes` session guard, weights-only `checkpoint_best.pt`, and automatic pruning (`keep_last_k=2`) to stay safely within Kaggle's `20 GB` `/kaggle/working` quota.
  - **Stage 1 (Pretrain steps 1–2)**: `val_all = 10.5238`, `checkpoint_latest.pt` + `checkpoint_best.pt` written (`exit_code=0`).
  - **Stage 2 (`--resume auto` steps 3–4)**: Resumed step/optimizer/scheduler state seamlessly (`tokens_seen = 1,024`, `val_all = 10.4702`, `val_math = 10.3869`, `val_zh = 10.5321`, `val_en = 10.4141`, `exit_code=0`).
  - **Stage 3 (Prompt-Masked Math SFT `--init-from checkpoint_best.pt` steps 1–2)**: Loaded pretrain weights (`strict=False`), masked prompt tokens (`-100`), evaluated multi-domain val (`val_all = 10.4569`, `exit_code=0`).

---

## 6. Clean-Directory Recovery & `SHA256SUMS` Verification
1. **Manifest Integrity**: `sha256sum -c M15_16_2_12_SHA256SUMS` verified **`49/49 OK`** (`502.34 MB` unpacked).
2. **Tag-Archive Retrieval (`codeload.github.com`)**: Downloaded `https://codeload.github.com/tryoooooofff/EEA/tar.gz/refs/tags/NLA-M15.16.2.12-Foundation-v1.0` (`1,282 MB` repo archive) and cloned `NLA-M15.16.2.12-Foundation-v1.0` into a fresh clean directory `/home/user/EEA/_recovery_test_m15_16_2_12`.
3. **Clean-Directory Load & Forward Verification**:
   - `sha256sum -c M15_16_2_12_SHA256SUMS` -> **`OK 49`** (`0` failures).
   - Loaded `nla_bilingual_spm32k.model` (`V=32,768`, Chinese+LaTeX round-trip exact), memmapped `train_shard_000.bin` (`10,000,227` tokens), `val_all.bin` (`3,981,071` tokens), `sft_tokens.bin` (`24,533,954` tokens), instantiated `NLAFoundationLM` (`95,378,688` params), and ran forward loss pass:
   - Exact output: `RECOVERY_OK vocab=32768 pre_s0=10000227 val=3981071 sft=24533954 params=95378688 loss=10.3179`
4. Removed `_recovery_test_m15_16_2_12/` and temporary `.tar.gz` archives after verification.

---

## 7. Key Deliverables Index
- **Training Notebook**: [`eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_12/notebooks/nla_m15_16_2_12_kaggle_training.ipynb`](../../../training/nla/m23-uir/m15_16_2_12/notebooks/nla_m15_16_2_12_kaggle_training.ipynb)
- **Kaggle Training Guide**: [`M15_16_2_12_KAGGLE_TRAINING_GUIDE.md`](./M15_16_2_12_KAGGLE_TRAINING_GUIDE.md)
- **Data Quality Report**: [`M15_16_2_12_DATA_QUALITY_REPORT.md`](./M15_16_2_12_DATA_QUALITY_REPORT.md)
- **Source & License Register**: [`M15_16_2_12_SOURCE_AND_LICENSE_REGISTER.csv`](./M15_16_2_12_SOURCE_AND_LICENSE_REGISTER.csv)
- **Corpus Manifest**: [`M15_16_2_12_CORPUS_MANIFEST.json`](./M15_16_2_12_CORPUS_MANIFEST.json)
- **Checksums & Artifact Manifest**: [`M15_16_2_12_SHA256SUMS`](./M15_16_2_12_SHA256SUMS) (`49` files) & [`artifact_manifest.json`](../../../training/nla/m23-uir/m15_16_2_12/artifact_manifest.json)
- **GitHub Release**: [`NLA-M15.16.2.12-Foundation-v1.0`](https://github.com/tryoooooofff/EEA/releases/tag/NLA-M15.16.2.12-Foundation-v1.0)
