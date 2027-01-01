# NLA M15.16.2.12 — Data Quality, Contamination & Tokenizer Audit Report

**Status:** `PARTIALLY READY — DATA SHORTFALL` (All quality, license, deduplication, contamination, and tokenizer gates passed; pretraining volume is `151.81M` tokens vs `500M` pilot / `1B` min / `2B` main target due to sandbox network allowlist & 12 GB disk limits.)

## 1. Corpus Overview (Exact Project-Tokenizer Counts)
Tokenized with the frozen project SentencePiece BPE tokenizer (`tokenizer/nla_bilingual_spm32k.model`, `V=32,768`, SHA-256 `0ab21315b665b0847197dd08c248d445795d3495bd7b4e1913cae7d646dfe013`):

| Split | Documents / Examples | Exact Tokens | Real vs Synthetic | Shards / Format |
|---|---:|---:|---|---|
| **Pretraining (`shards_pretrain/`)** | 205,816 docs | **151,811,648** | **90.25% Real** (137,011,303) / **9.75% Synthetic** (14,800,345) | 16 `uint16` `.bin` shards |
| **Validation (`shards_val/`)** | 5,338 docs | **3,981,071** | Stratified 2.5% holdout (`all`, `math`, `zh`, `en`, `science_code_logic`) | 5 `uint16` `.bin` slices |
| **Mathematics SFT (`shards_sft/`)** | **143,638** problems | **24,533,954** | 7,473 real GSM8K + 136,165 DeepMind/SymPy/in-repo | `math_sft_validated.jsonl` + `sft_tokens.bin` |
| **Total Combined Tokenized** | 354,792 | **180,326,673** | Synthetic strictly `<= 35%` (`9.75%` in pretraining) | Verified `SHA256SUMS` |

## 2. Domain & Language Mix (Pretraining Shards)

| Domain | Exact Tokens | Actual Share | Target Mix | Notes |
|---|---:|---:|---:|---|
| `math` | 72,483,889 | **47.75%** | 45% | `mathlib4`, `metamath/set.mm`, `sympy`, `numpy`, `julia`, DeepMind + SymPy worked math |
| `general` | 43,122,319 | **28.41%** | 20% | `mdn_en`, `mdn_zh`, `squad_train`, `cmrc2018_train`, capped `chinese_poetry`, `UD`, React/Vue/Rust docs |
| `science` | 23,076,437 | **15.20%** | 15% | `k8s_docs`, `scipy`, `astropy`, `sklearn`, `python_docs_zh`, `cpython_docs_en`, `d2l_zh/en`, `pandas`, `pytorch_docs`, `hf_transformers_docs` |
| `logic` | 6,091,518 | **4.01%** | 10% | `BIG-bench` reasoning tasks, `or-tools`, `mm0`, `z3`, causal/capacity planning traces |
| `code` | 5,286,976 | **3.48%** | 5% | `cpython/Lib`, `TheAlgorithms/Python`, `Algorithms-Explanation`, `golang`, `rust_ref`, `ThinkPython2` |
| `instruct` | 1,750,509 | **1.15%** | 5% | `Prompt-Engineering-Guide` (EN+ZH) + `PredMathIR` SymPy tool-call traces |

- **Language Balance (Pretraining)**: English `121,707,095` tokens (**80.17%**), Chinese `29,491,793` tokens (**19.43%**), Bilingual/Mixed `612,760` tokens (**0.41%**).
- **Known Source Quirks Audited**:
  - `chinese_poetry` was explicitly capped at `25 MB` raw (`7.76M` tokens; `20,077` excess items skipped) so classical poetry would not overwhelm modern Chinese prose (`mdn_zh`, `python_docs_zh`, `cmrc2018_train`, `d2l_zh`, `react_docs_zh`).
  - Manual inspection noted a minor fraction of `d2l_zh` appendix chapters contain untranslated English setup instructions despite originating from the Chinese repository.

## 3. Filtering, Deduplication & Contamination Verification

| Gate | Count / Result | Method |
|---|---:|---|
| Exact duplicate documents rejected | **12,264** | Normalized lowercase whitespace-collapsed SHA-256 |
| Near-duplicate documents rejected | **4,590** | 64-bit word/CJK 3-gram SimHash (`4 x 16`-bit LSH buckets, Hamming `<= 3`) |
| SFT-to-pretrain isolation rejections | **7,473** | GSM8K train & SFT question hashes excluded from pretraining |
| Low-quality / minified / short rejected | **3,620** | Length `< 80`, alnum/CJK ratio `< 0.35`, minified single-line `> 1800` chars |
| Poetry dominance cap rejections | **20,077** | `POETRY_CAP_BYTES = 25,000,000` |
| **Eval/Heldout/Sealed/Blind Contamination** | **0 exact / 0 13-gram** | Tested across `M15.16.2_Heldout140`, `MathGen_Dev100`, `Sealed160`, `BlindOOD160`, `cross_domain_eval_63`, `m15_16_2_{8,9,10}`, `m15_8`, `stage4/5/6` evals (`5,431` hashes, `17,015` 13-grams) |
| **Cross-Split Overlap (`pre` vs `val` vs `sft`)** | **0 / 0 / 0** | Verified post-sharding by `m15_16_2_12_audit_quality.py` |

## 4. Mathematics SFT Verification (`143,638` Problems)
- **Sources**: `45,000` Bilingual (`EN/ZH/Mixed`) Compositional SymPy/Fraction-verified (`PredMathIR v4`, depths `1..8`, all 12 numeric types); `72,000` DeepMind `mathematics_dataset` (`Apache-2.0`, all 56 modules); `7,473` GSM8K `train` (`MIT`); `19,165` deduplicated non-leaking in-repo NLA training problems.
- **1,000-Sample Post-Write Audit**: `1000/1000` valid structure & non-empty answer; `330/330` sampled `nla_compositional_sympy_v4` problems parsed cleanly as verified numeric/rational/interval outputs.

## 5. Tokenizer Audit (`nla_bilingual_spm32k.model`)
- **Vocabulary Size**: `32,768` exact (`uint16` shard compatible).
- **E5 Special Token IDs `0..24`**: **100% exact alignment** (`<pad>=0`, `<unk>=1`, `<num>=2`, `<bos>=3`, `<eos>=4`, `<num_0>..<num_7>=5..12`, ..., `<unit_factor_tag>=24`).
- **Atomic Symbols (`63` operators, units, tool tags)**: `0` failures (`km/h`, `m/s`, `°C`, `cm²`, `m³`, `≤`, `≥`, `×`, `÷`, `−`, `<tool_call>`, etc. preserved atomically).
- **Digit Splitting**: `split_digits=True` verified (`"x=12345+67890"` -> individual digit tokens).
- **Validation Audit (`2,000` docs, `2,532,093` tokens)**:
  - `<unk>` rate: **`0.000000`** (`0` tokens)
  - Exact lossless UTF-8 roundtrip (`decode(encode(x)) == x`): **`1.00000`** (`100%`)
  - Byte fallback excluding newline `<0x0A>`: **`0.515%`** overall (`0.072%` EN, `1.919%` ZH)
  - Bytes per token: **`2.737`** (`2.669` EN, `2.952` ZH)

## 6. Binary Shard Integrity & Manual Samples
- All `16/16` pretraining shards, `5/5` validation shards, and `sft_tokens.bin` passed SHA-256 verification and `max(token_id) < 32768`.
- **Verified Excerpts Across Domains**:
  - `math` (`nla_compositional_sympy_pretrain`, `zh`): `"Question: 某仪器单价为 ¥1416，批量采购 3 台可享 30% 折扣..."`
  - `math` (`deepmind_math/polynomials`, `en`): `"Problem [polynomials/add]: Let t be -4 + 0 + 5 + 2... Answer: 2*c**2 + 2*c + 2"`
  - `science` (`astropy_sci`, `en`): `"# Licensed under a 3-clause BSD style license... Astropy is a package intended to contain core functionality..."`
  - `general` (`chinese_poetry`, `zh`): `"菩萨蛮 其一：小山重叠金明灭..."`
  - `logic` (`bigbench_reason`, `en`): `"Task: Identify whether a given statement contains an anachronism..."`
  - `code` (`cpython_lib`, `en`): `"\"\"\"Record of phased-in incompatible language changes...\"\"\""`
  - `instruct` (`prompt_guide`, `zh`): `"# 关于 提示工程指南（Prompt Engineering Guide）是由 DAIR.AI 发起的项目..."`
