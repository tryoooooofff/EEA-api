# NLA M15.16.2.13 — Foundation Corpus Expansion & Data Acquisition Breakthrough Final Report

**Final Status:** `TARGET REACHED — 1B+ VALIDATED TOKENS`

---

## 1. Executive Summary
Starting from the frozen **M15.16.2.12** baseline (`151,811,648` validated pretraining tokens across `16` `uint16` shards), **M15.16.2.13** executed a multi-wave permissive corpus acquisition, compositional/SymPy-verified mathematical expansion, Agent-authored multi-paradigm problem creation, cross-corpus deduplication, contamination auditing, and streaming sharding pipeline using the **frozen** `nla_bilingual_spm32k.model` tokenizer (`V=32,768`, SHA-256 `0ab21315b665b0847197dd08c248d445795d3495bd7b4e1913cae7d646dfe013`).

- **Combined Validated Pretraining Corpus**: **`1,054,008,355` (`1.054B`) tokens** (**`6.94x`** expansion over M15.16.2.12) across **`107` `uint16` shards** (`train_shard_000.bin`..`train_shard_106.bin`, `2,108,016,710` shard bytes) and **`1,496,826` exact `BOS..EOS` documents**.
- **Real vs. Synthetic Ratio**: **`879,916,860` Real Licensed Human/Benchmark tokens (`83.48%`)** vs. **`174,091,495` Verified Synthetic + Agent-Authored tokens (`16.52%`)** — safely below the `35%` synthetic ceiling.
- **Zero Eval/Val/SFT Leaks**: `43,696` exact duplicates, `57,778` SimHash near-duplicates, and `612` validation-set overlaps blocked during ingest; `0` contamination leaks found in an independent post-shard audit of `5,005` stratified decoded documents from `train_shard_016..106.bin`.
- **No Training Executed**: Per mission scope, no GPU/CPU model pretraining or Math SFT was run (only a 4-step CPU load/forward/resume smoke check verifying full compatibility with `NLAFoundationLM` `95,378,688` params).

---

## 2. Corpus Comparison: M15.16.2.12 vs. M15.16.2.13

| Metric | M15.16.2.12 Baseline | M15.16.2.13 Net New | **M15.16.2.13 Combined** | Target / Constraint |
|---|---:|---:|---:|---|
| **Validated Tokens** | `151,811,648` | `902,196,707` | **`1,054,008,355`** | Min `500M` / Pref `1B` (**Cleared**) |
| **Shards (`uint16`)** | `16` (`000..015`) | `91` (`016..106`) | **`107` (`000..106`)** | `~10M` tokens/shard, `BOS==EOS` |
| **Documents (`BOS..EOS`)** | `205,816` | `1,291,010` | **`1,496,826`** | Clean doc boundaries |
| **Real Licensed Tokens** | `137,007,604` (`90.25%`) | `742,909,256` (`82.34%`) | **`879,916,860` (`83.48%`)** | Majority real text |
| **Synthetic + Authored** | `14,804,044` (`9.75%`) | `159,287,451` (`17.66%`) | **`174,091,495` (`16.52%`)** | `<= 35%` synthetic (**Cleared**) |
| **Val Split (`shards_val/`)** | `3,981,071` | `0` (preserved) | **`3,981,071` (`val-only`)** | Validation-only, untouched |
| **Math SFT (`shards_sft/`)** | `24,533,954` | `0` (preserved) | **`24,533,954` (`143,638` probs)** | Excluded from Stage-0 |

### Domain & Language Mix (`1,054,008,355` Tokens)
| Domain | Tokens | Share (%) | Guidance | Language | Tokens | Share (%) |
|---|---:|---:|---:|---|---:|---:|
| `math` | `292,446,745` | `27.75%` | `40%` | `en` | `786,349,071` | `74.61%` |
| `general` | `283,423,928` | `26.89%` | `25%` | `bilingual` | `156,540,839` | `14.85%` |
| `science` | `165,951,639` | `15.74%` | `15%` | `zh` | `111,091,279` | `10.54%` |
| `logic` | `150,970,869` | `14.32%` | `10%` | `mixed` | `27,166` | `0.00%` |
| `code` | `138,323,259` | `13.12%` | `5%` | **ZH + Bilingual Total** | **`267,632,118`** | **`25.39%`** |
| `instruct` | `22,891,915` | `2.17%` | `5%` | | | |

---

## 3. Data Sources, License Verification & Rejections
Full per-source accounting (`124` rows including rejected candidates) is recorded in `M15_16_2_13_SOURCE_AND_LICENSE_REGISTER.csv`.

### Major Real & Benchmark Additions
- **Instructions / Reasoning / Logic**: `allenai/natural-instructions` (`796` task-level permissive tasks verified across `Instance License` in `{Apache-2.0, MIT, CC-BY-4.0, CC0, Public Domain}` -> `304,836` kept docs, `224.02M` tokens); `google/BIG-bench` (`Apache-2.0`, train-safe non-heldout tasks -> `185,450` kept docs, `138.28M` tokens).
- **Real Math & Formal Proof**: `leanprover-community/mathlib4` (`Apache-2.0`, `25.86M` tokens), `deepmind/aqua` (`Apache-2.0`, train split only -> `19.05M` tokens), `sympy/sympy` (`BSD-3-Clause`), `google/or-tools` (`Apache-2.0`), `Z3Prover/z3` (`MIT`), `agda/agda-stdlib` (`MIT`), `leanprover-community/batteries` (`Apache-2.0`), `openai/miniF2F` (`MIT`, `valid` split only), `SVAMP` (`MIT`), `cp-algorithms` (`CC-BY-SA-4.0`), `art-of-linear-algebra` (`MIT`).
- **Chinese & Bilingual Corpus (`267.63M` ZH + Bilingual tokens)**: `doocs/leetcode` (`CC-BY-SA-4.0`, `28.77M` tokens), `NiuTrans/Classical-Modern/古文原文` (`Public Domain` pre-1912 classics, `14.94M` tokens), `chinese-xinhua` (`MIT`, `11.29M` tokens), `mdn/translated-content/zh-cn` (`CC-BY-SA-2.5`), `pingcap/docs-cn` (`Apache-2.0`), `Ethan-yt/CCLUE` train-only (`Apache-2.0`), `Snailclimb/JavaGuide` (`Apache-2.0`), `Vonng/ddia` (`CC-BY-SA-4.0`), `apache/doris-website` (`Apache-2.0`, `11.71M` tokens), `apache/flink`, `milvus-io/docs`, `PaddlePaddle/docs`.
- **English Prose, Science & Systems Docs**: `golang/go` (`BSD-3-Clause`, `25.62M` tokens), `freeCodeCamp/freeCodeCamp` (`BSD-3-Clause`, `19.98M` tokens), `nltk/nltk_data` permissive packages (`PD/CC-BY/MIT`, `14.12M` tokens), `MicrosoftDocs/sql-docs` (`CC-BY-4.0`, `12.92M` tokens), `cockroachdb/docs` (`CC-BY-4.0`, `12.59M` tokens), `nodejs/node` (`MIT`, `10.35M` tokens), `ClickHouse/ClickHouse` (`Apache-2.0`, `9.08M` tokens), `github/docs` (`CC-BY-4.0`), `mdn/content` (`CC-BY-SA-2.5`), `scipy/scipy`, `astropy/astropy`, `biopython`, `rdkit`, `kubernetes/website`, `python/cpython` (`PSF-2.0`), `rust-lang/rust` (`MIT/Apache-2.0`), `llvm/llvm-project` (`Apache-2.0`).

### Explicitly Rejected Sources (License / Noise / Prefix / Network Policy)
- **Non-Commercial / GPL / GFDL / Unclear Text Rights**: `allenai/natural-instructions` tasks with `Instance License` in `{Unknown, CC BY-NC*, GPL 3.0, Dedicated, Amazon, OANC, Copyright}` (`~1.61 GB` raw tasks excluded); `NiuTrans/Classical-Modern/双语数据` modern translations (excluded); `TheOdinProject/curriculum`, `ctf-wiki`, `vitejs/docs-cn`, `datawhalechina/{happy-llm,leedl-tutorial,easy-rl}`, `krahets/LeetCode-Book` (`CC-BY-NC-SA-4.0`); `TheAlgorithms/JavaScript` (`GPL-3.0`); `OI-wiki/OI-wiki` (`license=None`); `zake7749/Gossiping-Chinese-Corpus` (forum post copyright unclear).
- **LFS / Scripts-Only / External Allowlist Blocked**: `openai/prm800k` (LFS pointers), `C4_200M` (scripts only), `HuggingFace / FineWeb-Edu / OpenWebMath / CCI3-HQ` (blocked by sandbox outbound allowlist).

---

## 4. Synthetic & Agent-Authored Verification
All Wave 5 synthetic + Agent-authored problems (`174.09M` combined synthetic tokens = `16.52%` of total corpus) were generated disjointly from M15.16.2.12 seeds and verified programmatically:
- **Agent-Authored Problems (`agent_authored_math_logic.jsonl.gz`, `20` docs, `9,787` tokens)**: Hand-authored multi-paradigm derivations across `number_theory_crt`, `telescoping_series`, `algebra_vieta`, `physics_piecewise_kinematics`, `chemistry_limiting_reagent`, `stochastic_markov_absorbing`, `constraint_satisfaction_scheduling`, `propositional_contradiction`, `analytic_geometry_optimization`, `financial_mathematics`, `functional_equation`, `combinatorics_inclusion_exclusion`, `probability_bayes`, `integral_calculus_geometry`, `thermodynamics_ideal_gas`, `linear_algebra_spectral`, `electrical_circuits`, `discrete_recurrence`, `graph_shortest_path_negative_weights`, and `inequality_optimization` (EN + ZH). Every item passed independent SymPy / `Fraction` / SAT / simulator assertions before sharding (during authoring, the independent verifier caught and fixed an intermediate arithmetic slip in `bayes_sensor_13`).
- **Diverse Compositional Generators (`synth_m13_math_science_logic` + `synth_m13_wave5b`)**: `deepmind_math_m13` (`8.23M` tok, 56 modules), `compositional_dag_m13` (`20.74M` tok), `symbolic_sympy_m13` (`20.34M` tok), `calc_extrema_m13` (`18.45M` tok), `matrix3x3_m13` (`18.33M` tok, ZH), `formal_logic_m13` (`17.18M` tok), `finance_comp_m13` (`16.88M` tok), `quant_science_m13` (`15.25M` tok, ZH), `geom3d_m13` (`12.52M` tok), `prob_bayes_m13` (`11.37M` tok). All verified via SymPy residuals (`diff(antideriv) - f == 0`, `A*v - lam*v == 0`), exact `Fraction` arithmetic, SI dimensional positivity, and Horn-clause/state-machine simulators.

---

## 5. Deduplication, Contamination Audit & Integrity Checks
1. **Cross-Corpus 4-Layer Dedup**: Seeded from all `205,816` decoded docs in M15.16.2.12 `train_shard_000..015.bin`; rejected `43,696` exact Blake2b duplicates, `57,778` SimHash LSH (`Hamming <= 3`) near-duplicates, `612` validation overlaps, and `4,348` low-quality/short/repetitive items.
2. **Contamination Guard**: `M15.16.2_Heldout140` remains explicitly marked exposed and excluded (`10,769` eval hashes + `17,015` 13-grams blocked); `shards_val/*` matches M15.16.2.12 SHA-256 byte-for-byte (`validation-only`); `math_sft_validated.jsonl` (`287,276` hashes) excluded from pretraining.
3. **Post-Shard Independent Audit (`m15_16_2_13_verify_and_manifest.py`)**:
   - Verified all `107` shards (`train_shard_000..106.bin`): `1,054,008,355` tokens, `1,496,826` exact `BOS=3..EOS=4` pairs (`BOS == EOS` in every single shard), `0` `<unk>`, `0` `<pad>`, `min_id=3`, `max_id=32767`.
   - Stratified decoded scan of `5,005` docs across `train_shard_016..106.bin` confirmed **`0` eval/val contamination leaks** and **`300/300` (`100%`)** exact SentencePiece roundtrip fidelity.
4. **CPU Load/Forward/Resume Smoke Test (`cpu_smoke_verification.json`)**: Loaded all `107` shards via `MemmapPretrainDataset` into `NLAFoundationLM` (`95,378,688` params), executed steps `1..2` (`val_all=10.4929`) -> checkpoint save -> `--resume auto` steps `3..4` (`val_all=10.4845`).
5. **Checksums & Clean-Directory Recovery**: `128/128` files (`2.142 GB`) verified via `sha256sum -c M15_16_2_13_SHA256SUMS` and clean-directory recovery test.

---

## 6. Key Deliverable Paths
- **Reports & Registers (`eaa-agent-platform-infrastructure/reports/m23-uir/m15_16_2_13/`)**:
  - `M15_16_2_13_FINAL_REPORT.md`
  - `M15_16_2_13_CORPUS_MANIFEST.json`
  - `M15_16_2_13_SOURCE_AND_LICENSE_REGISTER.csv`
  - `M15_16_2_13_DATA_QUALITY_REPORT.md`
  - `M15_16_2_13_CONTAMINATION_AUDIT.json`
  - `M15_16_2_13_KAGGLE_TRAINING_GUIDE.md`
  - `M15_16_2_13_SHA256SUMS` & `artifact_manifest.json`
  - `cpu_smoke_verification.json`
- **Training Package (`eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_13/`)**:
  - `scripts/m15_16_2_13_*.py`, `configs/*.yaml`, `notebooks/nla_m15_16_2_13_kaggle_training.ipynb`
  - `shards_pretrain/train_shard_000..106.bin` + `shard_index.json`, `shards_val/*`, `M15_16_2_13_SHA256SUMS`, `artifact_manifest.json`
