# M14 Stage 1 — Language Foundation Pretraining Pilot Report

- **Date**: 2026-11-28 (UTC)
- **Branch**: `arena/45f74588-eea`
- **Baseline Model**: `E5_CorefCombined-seed43.pt` (`1,665,887` params, `T5_symbol_preserving` vocab `2,172`, SHA-256 `19d13508...`, untouched)
- **Corpus**: `1,067,883` deduplicated E5 tokens (`922,490` train / `66,105` val / `79,288` test; `44.56%` ZH / `43.84%` EN / `11.60%` Mixed; `98.62%` verified external open-license + `1.38%` original authored)
- **Master Artifacts**:
  - `training/nla/m23-uir/m14/artifacts/sanity_checks_10.json`
  - `training/nla/m23-uir/m14/artifacts/m14_master_results_summary.json`
  - `training/nla/m23-uir/m14/artifacts/exp_*_seed*.json` (all 9 full run logs)

---

## 1. Pre-Training Sanity Checks (10/10 Passed Before Training)

All 10 mandatory sanity checks (`m14/run_sanity_checks.py`) passed before launching any experiment:

| # | Sanity Check | Key Verified Evidence | Status |
|---:|---|---|---|
| 1 | Atomic UTF-8 & masking alignment (500 train seqs) | `0` split UTF-8 byte triplets, `0` special tokens masked, `0` mask-slot leaks, mean mask ratio `15.93%` | PASS |
| 2 | Adversarial zero target leakage (incl. Pre-GRU coref) | Swapped `男生` vs `女生` at masked position -> `max_abs_diff = 0.0` | PASS |
| 3 | Loss masking integrity (`ignore_index=-100`) | Mutating all unmasked logits by `+999.0` -> `loss_diff = 0.0` | PASS |
| 4 | Step-0 E5 invariance | Unmodified `E5` vs wrapped `wrapper.e5` bit-identical (`15.0`, identical heads) | PASS |
| 5 | Parameter & architecture accounting | E5 intact `1,665,887` params (`RelationalSlotGraph`, coref, aux heads preserved); frozen vocab `2,172` | PASS |
| 6 | Gradient flow & step-0 scaling fix | Caught initial unscaled loss `33.35` against `std=1.01` E5 embeddings; added `1/sqrt(d_model)` scaling -> `init_loss = 8.29`, smooth finite grads, downstream task heads untouched under `E1` | PASS |
| 7 | Save & reload bit-exact equivalence | Caught `model_state_dict` key mismatch before training; verified `0.0` MLM diff + direct `load_m13_rel_checkpoint` reload | PASS |
| 8 | Small-batch overfit convergence (8 seqs, 60 steps) | Loss `8.2486 -> 3.2077 -> 0.6614` (`91.98%` reduction, 0 NaNs) | PASS |
| 9 | Frozen benchmark span-locator integrity | All `348` target spans (`150` LangGen + `24` LangAcc × 2) cleanly isolated (`0` bad spans) | PASS |
| 10 | CPU throughput & raw `E0` snapshot | `6,485` tokens/sec (`~154s` per 1M tokens on 2 CPUs); raw `E0` RepGeo `30/50 (60.0%)`, E2E24 `17/24 (70.8%)` | PASS |

---

## 2. Sequential Experimental Ladder & Causal Design

Every experiment was executed sequentially and justified from measured evidence:

| Experiment | Mode | Trainable Params | MLM Head | MLM Tokens Seen | Replay Episodes | Key Mechanism Isolated |
|---|---|---:|---|---:|---:|---|
| **`E0_FrozenProbe`** | `E0_probe` | 17,853 | Weight-tied (`17.9K`) | 2,767,470 (3 ep) | 0 | **Causal Control**: 100% frozen E5 backbone; measures linguistic signal already present in `E5` |
| **`E1_PureMLM`** (`seeds 17,29,43`) | `E1` | 665,789 | Weight-tied (`17.9K`) | 3,689,960 (4 ep) | 0 | Pure MLM on E5 language backbone (`emb + BiGRU + seq_self_attn + coref_in_proj`); ZERO replay |
| **`E2_MLM_RelReplay`** (`seed 43`) | `E2` | 1,683,740 | Weight-tied (`17.9K`) | 3,689,960 (4 ep) | 6,144 | Justified by `E1` forgetting (`P5 53->37`, `15Q 13->7`): adds interleaved E5 relational/coref replay (`every 3 steps, w=0.75`) |
| **`E3_ControlledJoint`** (`seed 43`) | `E3` | 2,122,604 | Untied full-rank `192->2172` (`456.7K`) | 4,612,450 (5 ep) | 17,280 | Justified by `E2`'s remaining `emb` drift (`61.4`) & `15Q (8/15)`: untied head + 150-step head warmup + `every 2` replay (`w=1.5`) + L2 anchor (`1e-4`) + `WD=0` |
| **`E4_PartialFreeze`** (`seeds 17,29,43`) | `E4` | 779,085 | Untied full-rank `192->2172` (`456.7K`) | 3,689,960 (4 ep) | 13,824 | Justified by `E3`'s `BiGRU` drift (`9.28`) hurting `CorefSwap (8/10)`: freezes `BiGRU + coref + rel_graph + exec` (`drift=0.0`), trains `emb + seq_self_attn + untied MLMHead + replay + L2 anchor (2e-4)` |

---

## 3. Master Results Comparison (Uniform Schema Across All 9 Runs)

### 3.1 Language Foundation Metrics (Held-Out Test Split, Categories A–H, M14 Acceptance)

| Model (Seed) | Test PPL (All) | Test PPL (Lex Non-Byte) | ZH Lex PPL | EN Lex PPL | Mix Lex PPL | LangGen `sum_PLL` (150) | LangGen `ctx_PMI` (150) | Param-Free `RepGeo` (50) | M14 Acc Total (48) | M14 `Lang24` | M14 `E2E24` (Unseen) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0_FrozenProbe` (s43) | 468.23 | 568.37 | 1173.96 | 420.97 | 579.35 | 89 (59.3%) | 71 (47.3%) | 30 (60.0%) | 32 (66.7%) | 15/24 | 17/24 |
| `E1_PureMLM` (s17) | 139.87 | 204.56 | 569.12 | 138.18 | 163.40 | 80 (53.3%) | 68 (45.3%) | 28 (56.0%) | 34 (70.8%) | 18/24 | 16/24 |
| `E1_PureMLM` (s29) | 130.86 | 193.49 | 510.19 | 133.60 | 154.69 | 77 (51.3%) | 73 (48.7%) | 25 (50.0%) | 32 (66.7%) | 18/24 | 14/24 |
| `E1_PureMLM` (s43) | 132.97 | 194.90 | 534.79 | 132.28 | 156.86 | 80 (53.3%) | 71 (47.3%) | 27 (54.0%) | 33 (68.8%) | 17/24 | 16/24 |
| **`E1_PureMLM` (3-seed)** | **134.57 ± 4.71** | **197.65 ± 6.03** | **538.0 ± 29.6** | **134.7 ± 3.1** | **158.3 ± 4.5** | **79.0 ± 1.7 (52.7%)** | **70.7 ± 2.5 (47.1%)** | **26.7 ± 1.5 (53.3%)** | **33.0 ± 1.0 (68.8%)** | **17.7/24** | **15.3/24** |
| `E2_MLM_RelReplay` (s43) | 156.47 | 231.76 | 711.07 | 149.63 | 192.78 | 86 (57.3%) | 66 (44.0%) | 29 (58.0%) | 31 (64.6%) | 15/24 | 16/24 |
| **`E3_ControlledJoint` (s43)** | **107.89** | **164.54** | **334.62** | **125.91** | **135.75** | 82 (54.7%) | **81 (54.0%)** | 28 (56.0%) | 31 (64.6%) | 17/24 | 14/24 |
| `E4_PartialFreeze` (s17) | 163.67 | 216.37 | 599.95 | 140.31 | 242.93 | 83 (55.3%) | 77 (51.3%) | **35 (70.0%)** | 34 (70.8%) | 17/24 | 17/24 |
| `E4_PartialFreeze` (s29) | 164.43 | 220.66 | 634.51 | 140.59 | 253.23 | 80 (53.3%) | **82 (54.7%)** | 33 (66.0%) | 36 (75.0%) | 18/24 | 18/24 |
| `E4_PartialFreeze` (s43) | 164.18 | 220.00 | 640.85 | 139.78 | 247.46 | 82 (54.7%) | 78 (52.0%) | 32 (64.0%) | **37 (77.1%)** | **18/24** | **19/24** |
| **`E4_PartialFreeze` (3-seed)** | **164.09 ± 0.39** | **219.01 ± 2.31** | **625.1 ± 22.0** | **140.2 ± 0.4** | **247.9 ± 5.2** | **81.7 ± 1.5 (54.4%)** | **79.0 ± 2.7 (52.7%)** | **33.3 ± 1.5 (66.7%)** | **35.7 ± 1.5 (74.3%)** | **17.7/24** | **18.0/24** |

### 3.2 Per-Category Breakdown on Frozen Language Generalization Benchmark (Seed 43)

| Category | `E0_FrozenProbe` | `E1_PureMLM` | `E2_MLM_RelReplay` | `E3_ControlledJoint` | `E4_PartialFreeze` (s43 / 3-seed) |
|---|---|---|---|---|---|
| **A. Lexical** (`sum_PLL` / `PMI`) | 11/20 (PMI 10) | 11/20 (PMI 10) | 11/20 (PMI 9) | 11/20 (PMI **12**) | 11/20 (PMI 11) |
| **B. Polysemy** (`sum_PLL` / `PMI`) | 14/20 (PMI 8) | 12/20 (PMI 11) | 13/20 (PMI 8) | 14/20 (PMI **11**) | 13/20 (PMI 8–12) |
| **C. Syntax** (`sum_PLL` / `PMI`) | 12/20 (PMI 10) | 9/20 (PMI 7) | 11/20 (PMI 8) | 9/20 (PMI 10) | 9/20 (PMI 9) |
| **D. Sem Relations** (`sum_PLL` / `PMI`) | 13/20 (PMI 12) | 13/20 (PMI 11) | 14/20 (PMI 9) | 11/20 (PMI 9) | 10–12/20 (PMI 10–12) |
| **E. Compositional** (`sum_PLL` / `PMI`) | 11/20 (PMI 7) | 10/20 (PMI 9) | 10/20 (PMI 8) | 8/20 (PMI **11**) | 11/20 (PMI 10–13) |
| **F. Bilingual Code-Switch** (`sum_PLL` / `PMI`) | 7/10 (PMI 5) | 7/10 (PMI 5) | 8/10 (PMI 4) | 8/10 (PMI 5) | **8–9/10** (PMI **6–8/10**) |
| **G. Symbol/Numeric/Unit** (`sum_PLL` / `PMI`) | 12/20 (PMI 6) | 10/20 (PMI 9) | 11/20 (PMI **12**) | **13/20** (PMI 10) | 12/20 (PMI **11**) |
| **H. Long-Context** (`sum_PLL` / `PMI`) | 9/20 (PMI 13) | 8/20 (PMI 9) | 8/20 (PMI 8) | 8/20 (PMI 13) | 8/20 (PMI 11–14) |
| **Param-Free RepGeo: Cat A (20)** | 11/20 (55%) | 11/20 (55%) | 9/20 (45%) | 9/20 (45%) | **11–14/20 (mean 61.7%)** |
| **Param-Free RepGeo: Cat B Polysemy (20)** | 13/20 (65%) | 12/20 (60%) | 13/20 (65%) | 15/20 (75%) | **15–16/20 (mean 78.3%!)** |
| **Param-Free RepGeo: Cat F EN↔ZH (10)** | 6/10 (60%) | 4/10 (40%) | **7/10 (70%)** | 4/10 (40%) | 5–6/10 (mean 53.3%) |

---

## 4. Compute, Convergence & Checkpoint Manifest

All training ran cleanly on CPU-only sandbox (`2` cores, `3.8 GiB` RAM, PyTorch `2.15.0+cu132`, zero OOMs, zero NaNs):

| Experiment | Seed | Train Sec | Eff. Tok/s | Final `val_all` / `val_lex` | L2 Drift `(emb, gru, sa)` | Final Checkpoint SHA-256 |
|---|---:|---:|---:|---|---|---|
| `E0_FrozenProbe` | 43 | 300.1 | 9,221 | `6.118 / 6.417` | `(0.00, 0.00, 0.00)` | `102c89da...` |
| `E1_PureMLM` | 17 | 428.9 | 8,603 | `4.883 / 5.416` | `(75.75, 12.19, 11.88)` | `e38368e9...` |
| `E1_PureMLM` | 29 | 440.7 | 8,373 | `4.804 / 5.355` | `(76.15, 13.00, 12.99)` | `0469a1a4...` |
| `E1_PureMLM` | 43 | 425.5 | 8,672 | `4.829 / 5.369` | `(75.39, 13.02, 12.97)` | `f4025f4d...` |
| `E2_MLM_RelReplay` | 43 | 535.2 | 6,895 | `4.998 / 5.559` | `(61.44, 10.31, 9.96)` | `f1bb76b6...` |
| `E3_ControlledJoint` | 43 | 922.0 | 5,003 | **`4.580 / 5.154`** | `(5.26, 9.28, 8.24)` | `54e5d198...` |
| `E4_PartialFreeze` | 17 | 686.4 | 5,376 | `5.084 / 5.475` | `(4.41, 0.00, 6.93)` | `c8fd6d4e...` |
| `E4_PartialFreeze` | 29 | 663.1 | 5,565 | `5.086 / 5.494` | `(4.33, 0.00, 6.89)` | `ff3070fc...` |
| `E4_PartialFreeze` | 43 | 692.3 | 5,330 | `5.092 / 5.506` | `(4.37, 0.00, 6.84)` | `e7a2b578...` |

*(Full 64-char SHA-256 hashes recorded in `m14/artifacts/m14_master_results_summary.json`.)*

---

## 5. Deep Scientific Analysis: What Worked, What Hit a Ceiling, and Why

### 5.1 Genuine Verified Wins
1. **Massive Statistical Language Modeling Gain over Frozen `E5`**: Across held-out document-disjoint EN/ZH/Mixed prose, `E3_ControlledJoint` cut all-token perplexity by **77.0%** (`468.2 -> 107.9`) and **non-byte lexical Chinese perplexity by 3.51×** (`1174.0 -> 334.6`). Even with `80.6%` of E5 frozen, `E4_PartialFreeze` cut all-token perplexity by **65.0%** (`468.2 -> 164.1 ± 0.4`) and non-byte lexical perplexity by **61.5%** (`568.4 -> 219.0 ± 2.3`).
2. **Parameter-Free Semantic Geometry & Positive Unseen E2E Transfer in `E4_PartialFreeze`**:
   - **`E4_PartialFreeze` is the ONLY experiment that improved parameter-free contextual representation geometry (`30/50 = 60.0% -> 33.3 ± 1.5 / 50 = 66.7%`) across all 3 seeds** — driven especially by **Category B Polysemy (`13/20 = 65% -> 15.7/20 = 78.3%`, `+13.3 pp`!)**.
   - **`E4_PartialFreeze` achieved the highest M14 Structured Acceptance score (`35.7 ± 1.5 / 48 = 74.3%`, up to `37/48 = 77.1%` vs `E0`'s `32/48 = 66.7%`)**, improving BOTH `Lang24` (`15/24 -> 17.7/24`) AND **unseen E5 E2E tasks (`E2E24`: `17/24 -> 18.0 ± 1.0 / 24`, up to `19/24 = 79.2%`)**, gaining an unseen English coreference swap (`ACC_09_4`: `pears/plums -> 45.0`) and an unseen missing-info abstention (`ACC_12_1`).
3. **Clear Mechanistic Separation of Plasticity vs. Stability**:
   - **Untying `MLMHead` + 120–150 step head warmup + L2 anchor + `WD=0`** slashed embedding drift by **14.3×** (`75.39` in `E1` -> `5.26` in `E3`, `4.37` in `E4`), recovering Legacy Bench B/C (`29/30`, `28/30`) and Frozen 15Q (`12–13/15`).
   - **Freezing `BiGRU` + `coref` (`drift = 0.0`)** while updating `embedding + seq_self_attn` (`E4`) preserved `10/10` counterfactual coreference, `18/18` Phase 6, and `52.0 ± 0.0 / 60` Phase 5 across all 3 seeds.

### 5.2 Honest Ceiling Diagnosis (Why Fine-Grained Cloze `A–H` Stayed at `53–55%`)
Crucially, **we do NOT claim deep semantic mastery from PPL reduction alone**. On the 150-item fine-grained minimal-pair benchmark (`A–H`), `ctx_PMI` rose meaningfully (`47.3% -> 52.7%` in `E4`, `54.0%` in `E3`, with `F_bilingual` reaching `80–90%` and `G_symbol_unit` PMI jumping `30% -> 47–60%`), yet absolute minimal-pair accuracy remained modest (`~53–55%`). Three empirically measured structural ceilings explain why:
1. **Extreme Frozen-Tokenizer Fragmentation (`2,172` math-domain vocab)**: `56.45%` of Chinese prose tokens shatter into 3 UTF-8 bytes and most general English content words fragment into single letters (`a, e, i, s, t`), forcing a tiny `1.67M` encoder to expend most of its capacity reconstructing spelling/byte structure rather than higher-order semantics.
2. **Small Language Backbone Capacity (`647K` params; only `322K` unfrozen in `E4`)**: A `d_model=80`, 1-layer `seq_self_attn` (`192-dim`) encoder can learn broad lexical statistics and sharpen polysemy geometry, but cannot store wide world knowledge or delicate multi-clause compositional logic at `1.67M` total scale.
3. **Corpus & Step Budget Scope**: `3.7M–4.6M` E5 tokens seen on 2 CPU cores validates the architecture and forgetting dynamics cleanly, whereas true broad bilingual fluency requires Stage 2's expanded bilingual tokenizer (`12K–24K` vocab) + scaled Transformer/hybrid encoder (`10M–30M` params) + `50M–200M+` tokens.
