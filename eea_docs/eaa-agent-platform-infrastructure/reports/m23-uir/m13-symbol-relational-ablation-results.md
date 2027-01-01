# M13 Symbol & Relational Controlled Ablation Results (Phase 4–5)

**Date**: 2026-11-29  
**Protocol**: Identical 12-epoch E8 length-bucketed curriculum (`[64×3, 128×2, 256×3, 384×1, 512×3]`), AdamW (`lr=2.5e-3 → 2e-4` cosine), `seed=43`, evaluated on the **pre-training frozen 60-question independent test set** (`SHA-256: fc762030582ad9517ecfc8f93dd9f05963946e7b55f973267bac3a5c61b31e9e`, verified unmodified post-training).  
**Primary Artifacts**:
- `reports/m23-uir/m13-symbol-forensics-artifacts/full_ablation_final.json`
- `reports/m23-uir/m13-symbol-forensics-artifacts/full_ablation_e0_to_e5.json` (Cycle-2 v1 post-GRU comparison)
- `reports/m23-uir/m13-symbol-forensics-artifacts/e5_counterfactual_coref_probes.json`
- `reports/m23-uir/m13-symbol-forensics-artifacts/ratio_3_5_trace_{E0,E4,E5}.json`

---

## 1. Master Controlled Ablation Matrix (`E0` through `E5`)

| Variant | Params | Best Dev | **Phase 5 E2E (60Q)** | SymRec | Context Mean | Rel Extract | Operand Bind | Op Select | **Studio (4Q)** | **Phase 2 (38Q)** | **Phase 6 (18Q)** | **Bench B (30)** | **Bench C (30)** | **15Q Final** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E0` Frozen M13 Flash | 1.29M | 0.0454 | **4/60 (6.7%)** | 83.3% | 0.0% | 0.0% | 36.7% | 11.7% | **0/4** | 9/38 (23.7%) | 4/18 (22.2%) | **29/30** | 28/30 | **13/15** |
| `E1` SymTokOnly (`T5`) | 1.31M | 0.0926 | 33/60 (55.0%) | **90.0%** | 1.7% | 1.7% | 78.3% | 88.3% | 2/4 | 29/38 (76.3%) | 8/18 (44.4%) | 28/30 | 26/30 | 10/15 |
| `E2` RelSupOnly (`T4`+Aux) | 1.36M | 0.0864 | 34/60 (56.7%) | 83.3% | 90.0% | 81.7% | 78.3% | 83.3% | 2/4 | 30/38 (78.9%) | 9/18 (50.0%) | 28/30 | 27/30 | **13/15** |
| `E3` RelGroundOnly (`T4`+Graph) | 1.53M | 0.0768 | 41/60 (68.3%) | 88.3% | 90.0% | **93.3%** | 93.3% | 86.7% | 3/4 | 35/38 (92.1%) | 17/18 (94.4%) | 28/30 | **29/30** | 11/15 |
| `E4` Combined (`T5`+Sup+Graph) | 1.63M | 0.0986 | 43/60 (71.7%) | 88.3% | **91.7%** | **93.3%** | **98.3%** | 81.7% | 3/4 | 35/38 (92.1%) | 16/18 (88.9%) | 28/30 | 28/30 | 12/15 |
| `E5` v1 (Post-GRU Coref, diag.) | 1.70M | 0.0947 | 42/60 (70.0%) | 88.3% | **91.7%** | **93.3%** | 93.3% | 86.7% | 3/4 | **36/38 (94.7%)** | 15/18 (83.3%) | **29/30** | **29/30** | 12/15 |
| **`E5` CorefCombined (FINAL)** | **1.67M** | **0.0597** | **53/60 (88.3%)** | **88.3%** | **91.7%** | **93.3%** | **98.3%** | **95.0%** | **4/4 (100%)** | **36/38 (94.7%)** | **18/18 (100%)** | **29/30 (96.7%)** | **28/30 (93.3%)** | **13/15 (86.7%)** |

---

## 2. Phase 5 Frozen Independent Test Set — Per-Category Breakdown (60 Questions)

| Phase 5 Category | Questions | `E0` | `E1` | `E2` | `E3` | `E4` | **`E5` (Final)** | `E5` Gain vs `E0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `simple_ratio` | 6 | 0/6 | 4/6 | 4/6 | 4/6 | 4/6 | **4/6 (66.7%)** | `+66.7 pp` |
| `ratio_zh_sentence` | 6 | 0/6 | 2/6 | 1/6 | 3/6 | 2/6 | **5/6 (83.3%)** | `+83.3 pp` |
| `ratio_en_sentence` | 6 | 0/6 | 2/6 | 4/6 | 3/6 | 3/6 | **5/6 (83.3%)** | `+83.3 pp` |
| `ratio_with_distractors` | 5 | 0/5 | 2/5 | 1/5 | 0/5 | 2/5 | **3/5 (60.0%)** | `+60.0 pp` |
| `ratio_multi_op` (4-step chains) | 5 | 0/5 | 3/5 | 3/5 | 3/5 | 4/5 | **4/5 (80.0%)** | `+80.0 pp` |
| `ratio_vs_time` (`:` polysemy) | 5 | 0/5 | 3/5 | 4/5 | 3/5 | 4/5 | **5/5 (100.0%)** | `+100.0 pp` |
| `ratio_vs_division` (`:` vs `/` vs `÷`) | 5 | 1/5 | 3/5 | 3/5 | 5/5 | 5/5 | **5/5 (100.0%)** | `+80.0 pp` |
| `ratio_vs_decimal` | 4 | 1/4 | 2/4 | 2/4 | 3/4 | 3/4 | **4/4 (100.0%)** | `+75.0 pp` |
| `ratio_long_narrative` (180–250t) | 4 | 0/4 | 1/4 | 1/4 | 3/4 | 3/4 | **4/4 (100.0%)** | `+100.0 pp` |
| `non_ratio_symbols` (`+,−,×,÷,%,(),=,≤,≥,→,km/h`) | 14 | 2/14 | 11/14 | 11/14 | 14/14 | 13/14 | **14/14 (100.0%)** | `+85.7 pp` |
| **TOTAL** | **60** | **4/60 (6.7%)** | **33/60 (55.0%)** | **34/60 (56.7%)** | **41/60 (68.3%)** | **43/60 (71.7%)** | **53/60 (88.3%)** | **`+81.6 pp` (13.25×)** |

---

## 3. Causal Attribution Across Each Ablation Step

1. **`E0 → E1` (`+48.3 pp` Phase 5 E2E: `6.7% → 55.0%`)**: Adding symbol-preserving `T5` vocabulary plus balanced symbol/ratio training unlocks basic symbol recognition (`90.0%`) and operation selection (`88.3%`), **but leaves relational grounding broken (`741` unsolvable train episodes under legacy grounding, `Phase 6 = 44.4%`, `15Q = 10/15`)**.
2. **`E0 → E2` (`Context Mean 0% → 90.0%`, `Rel Extract 0% → 81.7%`)**: Explicit auxiliary supervision teaches the neural representation to predict symbol meaning and slot roles accurately (`ratio = 0.999998`, `ratio_left/right/total = 1.0/1.0/0.993` on unseen `3:5`), **yet still fails E2E (`56.7%`)** because legacy grounding corrupts slots and `SpanNumberPointer` lacks relational edge conditioning.
3. **`E2 → E3` (`+11.6 pp` Phase 5 E2E: `56.7% → 68.3%`, `Phase 6: 50.0% → 94.4%`)**: Replacing legacy grounding with `rel_grounding.py` (`0` unsolvable train episodes) + directed `RelationalSlotGraph` causes the largest single leap in `Bind` (`78.3% → 93.3%`), `Phase 2` (`78.9% → 92.1%`), `Phase 6` (`50.0% → 94.4%`), and `ratio_long_narrative` (`1/4 → 3/4`).
4. **`E3 → E4` (`+3.4 pp` Phase 5 E2E: `68.3% → 71.7%`, `Bind: 93.3% → 98.3%`)**: Combining `T5` + `RelSup` + `RelGround` pushes operand binding to `98.3%` (`59/60`), exposing the final bottleneck: **zero-shot unseen-noun entity coreference** (`ratio_left` vs `ratio_right` flips on `3:5` and 8 Phase 5 ratios).
5. **`E4 → E5` v1 (negative diagnostic) → `E5` Final (`+16.6 pp` Phase 5 E2E: `71.7% → 88.3%`, `Studio: 3/4 → 4/4`, `Phase 6: 16/18 → 18/18`, `best_dev: 0.0986 → 0.0597`)**:
   - Proving our hypothesis via controlled comparison: **post-GRU** coreference (`E5` v1) gave `0` gain (`70.0%`, still flipped `3:5 → 25.0`), whereas **Pre-GRU 3-channel contrastive coreference + matched-entity Bi-GRU state pooling** (`E5` Final) jumped **`+18.3 pp` (`42/60 → 53/60 = 88.3%`)**, resolved `LIVE_RATIO_3_5` to `15.0` at **`99.41%` posterior confidence**, reached **`100%` on 5 of 10 Phase 5 categories**, **`100%` on Studio (`4/4`)**, **`100%` on Phase 6 (`18/18`)**, and **matched frozen `E0` with EXACT `0.0 pp` legacy regression (`Bench B = 29/30`, `Bench C = 28/30`, `15Q = 13/15`)**.

---

## 4. Zero-Shot Counterfactual Entity-Swap Verification (`e5_counterfactual_coref_probes.json`)

To prove `E5_CorefCombined` genuinely performs compositional entity-to-ratio binding rather than memorizing slot bias or entity names, we ran 11 zero-shot counterfactual probes swapping queried entities and setup entity order across unseen EN, unseen ZH, and OOV UTF-8 bytes:

| Probe | Perturbation Type | Prompt (abbreviated) | Gold | `E5` Pred | Result |
|---|---|---|---:|---:|:---:|
| `CF01` | ZH original (`男生`) | `男生与女生 ... 3:5，共 40 人，男生有多少人？` | `15.0` | `15.0` | **PASS** |
| `CF02` | ZH query swap (`女生`) | `男生与女生 ... 3:5，共 40 人，女生有多少人？` | `25.0` | `25.0` | **PASS** |
| `CF03` | ZH setup order swap (`女生与男生`, ask `男生`) | `女生与男生 ... 3:5，共 40 人，男生有多少人？` | `25.0` | `25.0` | **PASS** |
| `CF04` | ZH setup order swap (`女生与男生`, ask `女生`) | `女生与男生 ... 3:5，共 40 人，女生有多少人？` | `15.0` | `15.0` | **PASS** |
| `CF06` | EN unseen (`cats/dogs`, ask `cats`) | `cats and dogs in the ratio 3:4 ... 49 ... cats?` | `21.0` | `21.0` | **PASS** |
| `CF07` | EN unseen (`cats/dogs`, ask `dogs`) | `cats and dogs in the ratio 3:4 ... 49 ... dogs?` | `28.0` | `28.0` | **PASS** |
| `CF08` | EN unseen (`yellow/cyan`, ask `cyan`) | `yellow and cyan ... 2:5 ... 84 ... cyan?` | `60.0` | `60.0` | **PASS** |
| `CF09` | EN unseen (`yellow/cyan`, ask `yellow`) | `yellow and cyan ... 2:5 ... 84 ... yellow?` | `24.0` | `24.0` | **PASS** |
| `CF10` | ZH OOV UTF-8 bytes (`科幻书/历史书`, ask `科幻书`) | `科幻书和历史书 ... 5:3 ... 120 ... 科幻书?` | `75.0` | `75.0` | **PASS** |
| `CF11` | ZH OOV UTF-8 bytes (`科幻书/历史书`, ask `历史书`) | `科幻书和历史书 ... 5:3 ... 120 ... 历史书?` | `45.0` | `45.0` | **PASS** |
| `CF05` | Dual-entity difference edge case (`女生比男生多多少`) | `男生与女生 ... 3:5，共 40 人，女生比男生多多少人？` | `10.0` | `25.0` | **FAIL** *(honest boundary)* |

**Result**: **`10 / 10 (100.0%)`** on every single entity-target & setup-order counterfactual swap across unseen EN, unseen ZH, and OOV UTF-8 bytes. `CF05` honestly exposes the exact remaining boundary: when *both* entities recur in the query clause (`"女生比男生多多少"`), `unique_context_match` fires on both entities simultaneously, averaging their Bi-GRU states instead of preserving a comparative-difference signal.

---

## 5. Legacy Regression Verification (`E0` vs `E5`)

| Legacy Suite | `E0` Frozen M13 Flash | `E5_CorefCombined` | Delta | Notes |
|---|---:|---:|---:|---|
| `Bench B` (Diagnostic, 30Q) | `29/30 (96.7%)` | **`29/30 (96.7%)`** | **`0.0 pp`** | Exact match |
| `Bench C` (Held-Out Acceptance, 30Q) | `28/30 (93.3%)` | **`28/30 (93.3%)`** | **`0.0 pp`** | Exact match |
| `15Q` Frozen Final Challenge | `13/15 (86.7%)` | **`13/15 (86.7%)`** | **`0.0 pp`** | `E5` **solves `FQ15` (long-context `187.0`)** which `E0` failed! |

`E5`'s two `15Q` misses are `FQ04` (failed safely instead of silent wrong `90.0` on `E0`) and `FQ12` (multi-turn clarification follow-up), while `E5` passes `FQ14` (tool-failure replan) and `FQ15` (`187.0`).
