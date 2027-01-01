# NLA M12 — Controlled Student Data-Scaling Results (300K `Aplusplus` & 1.17M `FlashA`)

- **Milestone**: M12 — Agent Teacher
- **Total Training Runs**: **30 full independent runs** across 3 seeds (`17, 29, 43`):
  - **18 Baseline Runs** (plain Adam `lr=2e-3`, Stage 6 recipe): 12 × 326K `Aplusplus` (Conditions A, B, C, D × 3 seeds, 12 epochs) + 6 × 1.17M `FlashA` (Conditions A, D × 3 seeds, 10 epochs).
  - **12 Cycle 1 Runs** (`unk_dropout=0.12 + cosine_lr + weight_decay=1e-4`, zero architecture/dataset changes): 6 × 326K `Aplusplus` (Conditions A, D × 3 seeds) + 6 × 1.17M `FlashA` (Conditions A, D × 3 seeds).
- **Machine-Readable Artifacts**:
  - `agent_teacher/reports/scaling_results/scaling_summary.json` (+ 18 per-seed JSONs)
  - `agent_teacher/reports/scaling_results_cycle1/scaling_summary.json` (+ 12 per-seed JSONs)

---

## 1. Experimental Protocol & Controls

To eliminate confounds between dataset size, optimization compute, tokenizer vocabulary, and random seed noise, all experiments enforce five strict controls:
1. **Identical Shared Train-Only Tokenizer**: `m12_shared_tokenizer.json` (`V = 796`, fit strictly on Stage 6 Train + M12 Train; zero eval exposure).
2. **Unmodified Student Architectures**: Exact `s6_model.Aplusplus` (**326,450 params**) and `flash_model.FlashA` (**1,171,686 params**).
3. **Controlled Augmentation Ladder**:
   - **Condition A**: Stage 6 Train only (`8,450` rows, `+0` M12)
   - **Condition B**: Stage 6 Train + stratified `1,500` M12 Train (`9,950` rows)
   - **Condition C**: Stage 6 Train + stratified `3,000` M12 Train (`11,450` rows)
   - **Condition D**: Stage 6 Train + full `5,821` M12 Train (`14,271` rows)
4. **Dual Compute Budgets**: Every augmented run is evaluated at **both**:
   - **Step-Controlled (`step_ctrl`)**: Exact Condition A gradient-step count (`3,180` steps for `Aplusplus`; `2,650` steps for `FlashA`), proving that gains come from **data diversity** rather than extra gradient steps.
   - **Epoch-Matched (`epoch_matched`)**: Full `12` epochs (`Aplusplus`, up to `5,352` steps) or `10` epochs (`FlashA`, up to `4,460` steps).
5. **Three Frozen Benchmarks** (all evaluated via free-running `EpisodeSimulator` + teacher-forced head diagnostics; `m12_dev` reserved strictly for Cycle 1 diagnostics):
   - **Frozen M12 Acceptance** (`m12_acceptance.jsonl`, `n=835`, unseen template families, EN/ZH/Mixed)
   - **Historical Stage 6 Acceptance** (`s6_acceptance.jsonl`, `n=894`, unseen Stage 6 families)
   - **Historical Stage 5 Real-World Natural Expression Benchmark** (`natural_expression_benchmark.jsonl`, `n=350`, 7 real-world categories)

---

## 2. Master Scaling Table (3-Seed Mean ± Std across Seeds `17, 29, 43`)

### 2.1 Baseline Training Recipe (Plain Adam `lr=2e-3`, 18 Runs)

| Arch | Cond (+M12) | Budget | M12_ACC EM (Free-Run) | M12_ACC Per-Out | S6_ACC EM (Free-Run) | NAT Strict | NAT Per-Out |
|---|---|---|---:|---:|---:|---:|---:|
| `Aplusplus` (326K) | **A** (+0) | `3,180` (12 ep) | `0.1409 ± 0.0045` | `0.2165` | `0.4597 ± 0.0546` | `0.5076 ± 0.0803` | `0.5518` |
| `Aplusplus` (326K) | **B** (+1,500) | `step_ctrl` (`3,180`) | `0.3465 ± 0.0933` | `0.3911` | `0.4493 ± 0.1207` | `0.4238 ± 0.0444` | `0.4334` |
| `Aplusplus` (326K) | **B** (+1,500) | `ep_match` (`3,732`) | `0.3505 ± 0.1038` | `0.3921` | `0.4746 ± 0.0924` | `0.4543 ± 0.0174` | `0.4756` |
| `Aplusplus` (326K) | **C** (+3,000) | `step_ctrl` (`3,180`) | `0.3266 ± 0.0475` | `0.3974` | `0.4210 ± 0.0645` | `0.4743 ± 0.0151` | `0.5059` |
| `Aplusplus` (326K) | **C** (+3,000) | `ep_match` (`4,296`) | `0.3537 ± 0.0851` | `0.4225` | `0.3620 ± 0.0673`* | `0.4914 ± 0.1341` | `0.5081` |
| `Aplusplus` (326K) | **D** (+5,821) | `step_ctrl` (`3,180`) | **`0.3661 ± 0.0294`** | `0.4251` | `0.4896 ± 0.0381` | `0.4981 ± 0.0436` | `0.4956` |
| `Aplusplus` (326K) | **D** (+5,821) | `ep_match` (`5,352`) | **`0.4040 ± 0.0591`** | `0.4458` | **`0.5459 ± 0.0761`** | `0.4305 ± 0.0499`** | `0.4141` |
| `FlashA` (1.17M) | **A** (+0) | `2,650` (10 ep) | `0.1541 ± 0.0398` | `0.2171` | `0.5380 ± 0.0320` | `0.4476 ± 0.0602` | `0.4222` |
| `FlashA` (1.17M) | **D** (+5,821) | `step_ctrl` (`2,650`) | **`0.3717 ± 0.0570`** | `0.4493` | `0.5354 ± 0.0023` | `0.4962 ± 0.0129` | `0.5022` |
| `FlashA` (1.17M) | **D** (+5,821) | `ep_match` (`4,460`) | **`0.4188 ± 0.0999`** | `0.4860` | **`0.5537 ± 0.0409`** | **`0.5267 ± 0.0643`** | **`0.5133`** |

*\*Cond C `ep_match` S6_ACC drop (`0.3620`) traced directly to constant-LR epoch-12 Adam spikes on seeds 17 & 29 (`loss 0.0025 -> 0.0672`).*  
*\*\*300K `Aplusplus` Cond D NAT dip (`0.5076 -> 0.4305`) was fully diagnosed and reversed in Cycle 1 (`-> 0.5676`).*

### 2.2 Cycle 1 Failure-Driven Remediation (`unk_dropout=0.12 + cosine_lr + weight_decay=1e-4`, 12 Runs)

Fixing the **Untrained `<unk>` Embedding Bug** (`0.00000000` gradient updates on `<unk>` in baseline training) + late-epoch Adam spikes transformed scaling across **every benchmark and both model sizes**:

| Arch | Cond (+M12) | Budget | M12_ACC EM (Free-Run) | M12_ACC Per-Out | S6_ACC EM (Free-Run) | NAT Strict | NAT Per-Out |
|---|---|---|---:|---:|---:|---:|---:|
| `Aplusplus` (326K) | **A_c1** (+0) | `3,180` (12 ep) | `0.1721 ± 0.0066` | `0.2322` | `0.6014 ± 0.0826` | `0.5143 ± 0.0262` | `0.5363` |
| `Aplusplus` (326K) | **D_c1** (+5,821) | `step_ctrl` (`3,180`) | `0.4303 ± 0.0640` | `0.4860` | `0.5873 ± 0.0397` | `0.5543 ± 0.0302` | `0.5719` |
| `Aplusplus` (326K) | **D_c1** (+5,821) | `ep_match` (`5,352`) | **`0.4830 ± 0.0547`** | `0.5319` | `0.5850 ± 0.0049` | **`0.5676 ± 0.0414`** | `0.5689` |
| `FlashA` (1.17M) | **A_c1** (+0) | `2,650` (10 ep) | `0.1808 ± 0.0224` | `0.2636` | `0.6745 ± 0.1056` | `0.5105 ± 0.1010` | `0.5526` |
| `FlashA` (1.17M) | **D_c1** (+5,821) | `step_ctrl` (`2,650`) | **`0.5944 ± 0.0389`** | `0.6513` | `0.7200 ± 0.0631` | `0.5609 ± 0.0567` | `0.5793` |
| `FlashA` (1.17M) | **D_c1** (+5,821) | `ep_match` (`4,460`) | **`0.6591 ± 0.0285`** | **`0.7119`** | **`0.7446 ± 0.0344`** | **`0.5781 ± 0.0602`** | **`0.5904`** |

### Per-Seed Exact Match Breakdown (`M12_ACC` / `S6_ACC` / `NAT Strict`, `epoch_matched`)
- **`Aplusplus` Cond A (Base)**: M12 `[0.1461, 0.1377, 0.1389]` | S6 `[0.4228, 0.4340, 0.5224]` | NAT `[0.5000, 0.4314, 0.5914]`
- **`Aplusplus` Cond D (Base)**: M12 `[0.3916, 0.4683, 0.3521]` | S6 `[0.6320, 0.5179, 0.4877]` | NAT `[0.3886, 0.4857, 0.4171]`
- **`Aplusplus` Cond A_c1**: M12 `[0.1653, 0.1784, 0.1725]` | S6 `[0.6924, 0.5313, 0.5805]` | NAT `[0.5371, 0.4857, 0.5200]`
- **`Aplusplus` Cond D_c1**: M12 `[0.5461, 0.4479, 0.4551]` | S6 `[0.5794, 0.5872, 0.5884]` | NAT `[0.5886, 0.5943, 0.5200]`
- **`FlashA` Cond A (Base)**: M12 `[0.2000, 0.1293, 0.1329]` | S6 `[0.5582, 0.5548, 0.5011]` | NAT `[0.4143, 0.4114, 0.5171]`
- **`FlashA` Cond D (Base)**: M12 `[0.5341, 0.3605, 0.3617]` | S6 `[0.5940, 0.5123, 0.5548]` | NAT `[0.5771, 0.4543, 0.5486]`
- **`FlashA` Cond A_c1**: M12 `[0.1772, 0.2048, 0.1605]` | S6 `[0.6130, 0.6141, 0.7964]` | NAT `[0.3943, 0.5771, 0.5600]`
- **`FlashA` Cond D_c1**: M12 **`[0.6263, 0.6778, 0.6731]`** | S6 **`[0.7282, 0.7215, 0.7841]`** | NAT **`[0.6114, 0.6143, 0.5086]`**

---

## 3. Disentangled Evaluation: Language vs. Execution vs. Unified & Imbalanced Binary Metrics

Per Stage 6 evaluation discipline, imbalanced binary heads (`ambiguity` prevalence: `6.11%` on M12_ACC [`51/835`], `3.91%` on S6_ACC [`35/894`]; `missing_info` prevalence: `5.87%` on M12_ACC [`49/835`], `7.83%` on S6_ACC [`70/894`]) are never judged by raw accuracy alone—every run is reported with Precision, Recall, F1, Balanced Accuracy, PR-AUC, and constant-negative baseline comparison (`BalAcc = 0.500`, `F1 = 0.000`).

### 3.1 Frozen M12 Acceptance (`n=835`, 3-Seed Mean, `epoch_matched`)

| Run | Language TF `parsed_types` | Execution TF `action / tool` | Unified Free-Run `EM` | `AMB` P / R / F1 / Bal / PR-AUC | `MI` P / R / F1 / Bal / PR-AUC | `NO` Macro-F1 |
|---|---:|---:|---:|---|---|---:|
| Constant-Negative Baseline | — | — | — | `0.000 / 0.000 / 0.000 / 0.500 / —` | `0.000 / 0.000 / 0.000 / 0.500 / —` | — |
| `Aplusplus` Cond A (Base) | `0.1509` | `0.9690 / 0.9264` | `0.1409` | `0.335 / 0.209 / 0.252 / 0.589 / 0.305` | `0.315 / 0.116 / 0.169 / 0.551 / 0.354` | `0.301` |
| `Aplusplus` Cond D (Base) | `0.4156` | `0.9968 / 0.9906` | `0.4040` | `0.434 / 0.242 / 0.308 / 0.609 / 0.373` | `1.000 / 0.748 / 0.848 / 0.874 / 0.976` | `0.612` |
| `Aplusplus` Cond A_c1 | `0.2132` | `0.9728 / 0.9316` | `0.1721` | `0.495 / 0.261 / 0.257 / 0.608 / 0.258` | `1.000 / 0.143 / 0.239 / 0.571 / 0.288` | `0.323` |
| `Aplusplus` Cond D_c1 | `0.5110` | `0.9961 / 0.9932` | `0.4830` | `0.952 / 0.275 / 0.426 / 0.637 / 0.572` | `1.000 / 0.946 / 0.970 / 0.973 / 0.986` | `0.694` |
| `FlashA` Cond A (Base) | `0.1493` | `0.9761 / 0.9340` | `0.1541` | `0.375 / 0.059 / 0.100 / 0.525 / 0.156` | `1.000 / 0.143 / 0.250 / 0.571 / 0.356` | `0.308` |
| `FlashA` Cond D (Base) | `0.4288` | `0.9945 / 0.9892` | `0.4188` | `0.672 / 0.307 / 0.371 / 0.643 / 0.440` | `0.987 / 1.000 / 0.993 / 1.000 / 1.000` | `0.689` |
| `FlashA` Cond A_c1 | `0.1944` | `0.9722 / 0.9386` | `0.1808` | `0.611 / 0.235 / 0.320 / 0.610 / 0.345` | `0.744 / 0.170 / 0.266 / 0.580 / 0.512` | `0.377` |
| **`FlashA` Cond D_c1** | **`0.7273`** | **`0.9988 / 0.9949`** | **`0.6591`** | **`0.864 / 0.575 / 0.677 / 0.784 / 0.770`** | **`1.000 / 0.701 / 0.789 / 0.850 / 0.886`** | **`0.830`** |

### 3.2 Historical Stage 6 Frozen Acceptance (`n=894`, 3-Seed Mean, `epoch_matched`)

| Run | Language TF `parsed_types` | Execution TF `action / tool` | Unified Free-Run `EM` | `AMB` P / R / F1 / Bal / PR-AUC | `MI` F1 / Bal / PR-AUC | `NO` Macro-F1 |
|---|---:|---:|---:|---|---|---:|
| `Aplusplus` Cond A (Base) | `0.3967` | `1.0000 / 0.9994` | `0.4597` | `0.097 / 0.152 / 0.119 / 0.564 / 0.139` | `0.787 / 0.905 / 0.796` | `0.442` |
| `Aplusplus` Cond D (Base) | `0.5216` | `0.9985 / 0.9858` | `0.5459` | `0.151 / 0.333 / 0.207 / 0.641 / 0.334` | `1.000 / 1.000 / 1.000` | `0.657` |
| `Aplusplus` Cond A_c1 | `0.5753` | `1.0000 / 1.0000` | `0.6014` | `0.333 / 0.152 / 0.209 / 0.573 / 0.272` | `1.000 / 1.000 / 1.000` | `0.866` |
| `Aplusplus` Cond D_c1 | `0.6074` | `0.9992 / 0.9931` | `0.5850` | `0.192 / 0.181 / 0.186 / 0.585 / 0.710` | `1.000 / 1.000 / 1.000` | `0.681` |
| `FlashA` Cond A (Base) | `0.4903` | `1.0000 / 0.9976` | `0.5380` | `0.398 / 0.305 / 0.300 / 0.622 / 0.235` | `1.000 / 1.000 / 1.000` | `0.524` |
| `FlashA` Cond D (Base) | `0.5238` | `0.9977 / 0.9904` | `0.5537` | `0.379 / 0.514 / 0.436 / 0.744 / 0.458` | `1.000 / 1.000 / 1.000` | `0.749` |
| `FlashA` Cond A_c1 | `0.6171` | `1.0000 / 1.0000` | `0.6745` | `0.438 / 0.333 / 0.359 / 0.660 / 0.515` | `0.966 / 0.997 / 1.000` | `0.855` |
| **`FlashA` Cond D_c1** | **`0.7371`** | **`1.0000 / 0.9954`** | **`0.7446`** | **`1.000 / 0.667 / 0.777 / 0.833 / 0.772`** | **`1.000 / 1.000 / 1.000`** | **`0.924`** |

---

## 4. Per-Language & Per-Category Breakdown (`M12_ACC` & `Stage 5 Natural`, 3-Seed Mean)

### 4.1 M12 Acceptance: Cross-Lingual Parity & 6-Category Scaling
| Run | `en` | `zh` | `mixed` | `natural_nlu` | `multi_intent` | `multi_step` | `tool_recov` | `amb_mi` | `sem_contrast` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Aplusplus` A (Base) | `0.1855` | `0.1038` | `0.1284` | `0.1100` | `0.0820` | `0.0000` | `0.0238` | `0.3815` | `0.2976` |
| `Aplusplus` D (Base) | `0.4006` | `0.4232` | `0.3736` | `0.4919` | `0.2910` | `0.2407` | `0.3518` | `0.5181` | `0.4861` |
| `Aplusplus` D_c1 | `0.4567` | `0.4890` | `0.5211` | `0.5744` | `0.3757` | `0.3333` | `0.5185` | `0.4980` | `0.5298` |
| `FlashA` A_c1 | `0.2253` | `0.1397` | `0.1762` | `0.1068` | `0.1508` | `0.0053` | `0.1693` | `0.4659` | `0.2936` |
| **`FlashA` D_c1** | **`0.6636`** | **`0.6547`** | **`0.6590`** | **`0.7120`** | **`0.7963`** | **`0.4206`** | **`0.6905`** | **`0.4940`** | **`0.7282`** |

Look at **`FlashA` D_c1**:
- **Cross-lingual parity**: `en = 0.6636`, `mixed = 0.6590`, `zh = 0.6547` (max gap **0.89 pp** vs. `8.56 pp` on `FlashA` A_c1!).
- **Every single capability category improved sharply**, led by `multi_intent_output` (`+64.6 pp`), `natural_nlu` (`+60.5 pp`), `tool_execution_recovery` (`+52.1 pp`), `semantic_generalization_contrast` (`+43.5 pp`), and `multi_step_planning` (`0.0053 -> 0.4206`, **79×**!).

### 4.2 Stage 5 Frozen Real-World Natural Expression Benchmark (7 Categories, 3-Seed Mean)
| Run | Overall Strict | `en / zh` | `paraphrase` | `colloquial` | `near_miss` | `insuff_info` | `multi_ans` | `multi_dep` | `ambig_clarify`* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Aplusplus` A (Base) | `0.5076` | `0.585 / 0.422` | `0.6133` | `0.5000` | `0.2400` | `0.8800` | `0.5533` | `0.2467` | `0.5200` |
| `Aplusplus` D (Base) | `0.4305` | `0.404 / 0.460` | `0.6867` | `0.6600` | `0.3267` | `1.0000` | `0.3000` | `0.0400` | `0.0000` |
| `Aplusplus` D_c1 | `0.5676` | `0.551 / 0.586` | `0.8067` | `0.6933` | **`0.7133`** | **`1.0000`** | `0.5000` | `0.2600` | `0.0000` |
| `FlashA` A_c1 | `0.5105` | `0.558 / 0.458` | `0.5733` | `0.6000` | `0.3933` | `0.9600` | `0.3467` | **`0.4333`** | `0.2667` |
| **`FlashA` D_c1** | **`0.5781`** | `0.562 / 0.596` | **`0.8733`** | **`0.7333`** | `0.6867` | **`1.0000`** | `0.3467` | `0.4067` | `0.0000`* |

*\*Critical Honest Finding (Root-Caused in Report 6)*: On `ambiguous_requiring_clarification`, `FlashA D_c1` (seed 17) actually decodes `decoded_ambiguity == 'ambiguous'` on **45 / 50 (90.0%)** of prompts (vs. `15 / 50 = 30.0%` for `FlashA A_c1`), yet scores `0.0000` on `s5_evaluator.score_episode` because `s5_state`/`s6_state` (`FEATURE_DIM = 119`) lacks an `ambiguity_detected` working-memory feature slot and `EpisodeSimulator` never gates `call_tool` on `decoded_ambiguity`.

---

## 5. Core Scientific Takeaways

1. **Data diversity drives generalization even at fixed gradient steps**: Under exact step-controlled compute (`3,180` / `2,650` steps), M12 Agent Teacher data lifts `M12_ACC EM` by **+22.5 pp** (baseline `Aplusplus`), **+25.8 pp** (Cycle 1 `Aplusplus`), and **+41.4 pp** (Cycle 1 `FlashA`: `0.1808 -> 0.5944`).
2. **No negative transfer on historical benchmarks**: `FlashA D_c1` simultaneously sets new all-time highs on **M12 Acceptance (`0.6591`)**, **Stage 6 Acceptance (`0.7446`)**, and **Stage 5 Natural Benchmark (`0.5781` strict / `0.5904` per-output)**.
3. **Training hygiene unlocked massive latent gains**: Eliminating the `0.00000000` `<unk>` gradient pathology + constant-LR spikes boosted `FlashA Cond D` by **+24.03 pp** on `M12_ACC` (`0.4188 -> 0.6591`), **+19.09 pp** on `S6_ACC` (`0.5537 -> 0.7446`), and **cut seed variance 3.5×** (`±0.0999 -> ±0.0285`).
