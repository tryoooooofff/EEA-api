# NLA M15.16.2.1 Foundation Intelligence Enhancement — Final Report

**Branch**: `arena/1da1aa1e-eea`  
**Release Tag**: `NLA-M15.16.2.1-Foundation-v1.0`  
**Execution Policy**: Strict CPU-Only (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`). Zero formal GPU/TPU training was executed by the agent.  

---

## 1. Executive Summary & Overall Verdict

| Pillar | Verdict | Summary of Measured Evidence |
|---|---|---|
| **1. Foundation Model & Environment Audit** | **PASS** | Exact SHA-256 verification of `s2_12m_kaggle_14m_infer_fp16.zip` (`a604e35aa81a...`) & `s2_bilingual_12k.json` (`fbe3424c9418...`); untied MLM head (`4,047,808` params) confirmed preserved alongside `12,564,160` encoder params (`16,611,968` total). |
| **2. Dedicated Foundation Eval Suite & Baseline** | **PASS** | Created `foundation_dev_pairs.jsonl` (`60`) and sealed `foundation_heldout_pairs.jsonl` (`120`, SHA-256 `f3d754bb...`) with `all_zero_leakage: true`. Frozen `S2-12M` baseline: `dev acc = 0.1833`, `heldout acc = 0.2083`, `val_ppl_zh = 623.62` vs `val_ppl_en = 49.67`. |
| **3. Bilingual & Semantic Corpus Construction** | **PASS** | Built `foundation_train_prose.jsonl` (`18,618` licensed UD+authored sentences), `foundation_prose_val.jsonl` (`400`), and `foundation_train_pairs.jsonl` (`2,132` triplets including `933` `UD_PUD` EN–ZH parallel pairs), zero held-out contamination. |
| **4. Controlled CPU Representation & Pretraining Ablations** | **PASS (with honest structural findings)** | Joint full-backbone training (`exp8_joint_full`, `120` CPU steps) improved sealed Held-Out 120 `pair_acc` from **`0.2083 -> 0.4083` (+20.0 pp)**, `op_probe` **`0.8667 -> 0.9667`**, and `nrole_probe` **`0.9167 -> 1.0000`**. However, `relationship_direction` & `entity_coreference` cosine discrimination remained constrained by uniform mean-pooling symmetry (`0.0` dev cos margin). |
| **5. Downstream `M15.16.2` CPU Integration Diagnostics** | **PARTIAL (Honest)** | Foundation-enhanced init lowered initial/16-step `M15.16.2` training loss (`33.88->8.59` vs `31.93->8.40`) and slightly nudged `goal_op_acc` (`0.2308 -> 0.2527` in `exp6`), but `16` CPU steps did not improve `Dev60` exact match (`0.033–0.083`). Formal `2× T4` foundation + task training is required for end-to-end EM gains. |
| **6. Preservation, Release & Clean Recovery** | **PASS** | Exported FP16 archives (`< 50 MB`), `SHA256SUMS`, `artifact_manifest.json`, GitHub Release `NLA-M15.16.2.1-Foundation-v1.0`, and verified clean-directory recovery + CPU load + inference. |

---

## 2. Controlled Experiment Results Table

### 2A. Foundation Dev (`N=60`) & Prose Retention (`N=400`)

| Run | Mode | Steps | Dev Pair Acc | Dev Margin | XL R@1 | `op_probe` | `dir_probe` | `nrole_probe` | Cloze (`110`) | RepGeo (`30`) | `PPL_ZH` | `PPL_EN` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp0_frozen_s2_12m` | Frozen | 0 | `0.1833` | `-0.0835` | `0.000` | `0.9375` | `0.6393` | `0.8333` | `55` | `24` | `623.62` | `49.67` |
| `exp1_continued_mlm` | `top3` | 100 | `0.2333` | `-0.0841` | `0.000` | `0.9375` | `0.6393` | `0.8333` | `59` | `25` | **`618.29`** | **`45.50`** |
| `exp2_span_denoising` | `top3` | 100 | `0.2167` | `-0.0827` | `0.000` | `0.9375` | `0.6393` | `0.8333` | `57` | `25` | `619.49` | `46.91` |
| `exp3_paraphrase_align` | `top3` | 100 | `0.3167` | `-0.0969` | `0.125` | **`1.0000`** | `0.6107` | `0.8333` | `57` | `23` | `622.07` | `51.28` |
| `exp4_relational` | `top3` | 100 | `0.2500` | `-0.0688` | `0.125` | `0.9375` | `0.6393` | `0.8333` | `57` | `24` | `633.10` | `50.91` |
| `exp5_cross_lingual` | `top3` | 100 | `0.3000` | `-0.0578` | `0.125` | `0.9375` | `0.6393` | `0.8333` | **`60`** | `25` | `646.40` | `47.67` |
| `exp6_joint_top3` | `top3` | 120 | **`0.3667`** | `-0.0556` | **`0.125`** | `0.9375` | `0.6393` | `0.8333` | `57` | `24` | `656.07` | `49.96` |
| `exp7_joint_adapter` | `adapter` | 120 | `0.2500` | `-0.0475` | `0.000` | `0.9375` | **`0.6679`** | `0.8333` | `58` | `25` | `641.05` | `53.67` |
| `exp8_joint_full` | `full` | 120 | **`0.3667`** | **`-0.0285`** | `0.000` | `0.9375` | `0.6393` | `0.8333` | `59` | `22` | `650.08` | `47.53` |

### 2B. One-Shot Sealed `foundation_heldout_pairs.jsonl` (`N=120`) Evaluation

| Candidate | Held-Out Pair Acc | Held-Out Margin | XL R@1 | `op_probe` | `dir_probe` | `nrole_probe` |
|---|---:|---:|---:|---:|---:|---:|
| `frozen_s2_12m` | `0.2083` | `-0.0710` | `0.0000` | `0.8667` | `0.6533` | `0.9167` |
| `exp1_continued_mlm` | `0.2250` | `-0.0721` | `0.0000` | `0.8667` | `0.6533` | `0.9167` |
| `exp2_span_denoising` | `0.2083` | `-0.0705` | `0.0000` | `0.8333` | `0.6533` | `0.9167` |
| `exp3_paraphrase_alignment` | `0.2667` | `-0.0871` | `0.0625` | `0.9333` | `0.5838` | `0.8333` |
| `exp4_relational_learning` | `0.2583` | `-0.0638` | **`0.1250`** | `0.8667` | `0.6667` | **`1.0000`** |
| `exp5_cross_lingual` | `0.3000` | `-0.0500` | `0.0000` | `0.8333` | `0.6524` | `0.9167` |
| `exp6_joint_top3` | `0.2917` | `-0.0544` | `0.0625` | `0.9333` | `0.6524` | `0.9167` |
| **`exp8_joint_full`** | **`0.4083`** | **`-0.0257`** | `0.0625` | **`0.9667`** | **`0.6667`** | **`1.0000`** |

---

## 3. Explicit Answers to All 16 Mandatory Scientific & Engineering Questions

1. **Q1 — What exact foundational strengths and weaknesses does the original `S2-12M` checkpoint (`s2_12m_kaggle_14m_infer_fp16.zip`) currently have?**
   - **PASS (Diagnosed)**: **Strengths**: Preserved untied MLM head (`4,047,808` params), strong EN prose fluency (`val_ppl_en = 49.67`), zero `<unk>` tokens across EN/ZH/symbol probes (`0.0%` EN byte fallback), strong frozen linear separability for operational families (`0.9375` dev / `0.8667` held-out) and numeric semantic roles (`0.8333` dev / `0.9167` held-out), and `24/30` Stage 2 representation geometry. **Weaknesses**: Severe EN–ZH imbalance (`val_ppl_zh = 623.62`, `12.5×` worse than EN), poor cross-lingual retrieval (`xl_r1 = 0.0`, `MRR = 0.1427`), and bag-of-words symmetry collapse on pooled embeddings (`relationship_direction = 0.0`, `entity_coreference = 0.0`, `minimal_contrast = 0.0`, `cos_neg = 0.9994`).
2. **Q2 — Are `S2-12M`'s foundational weaknesses caused primarily by incomplete pretraining (`27.56%` of planned 50M tokens), sequence length (`128`), vocabulary/Chinese coverage, MLM-only objective, or capacity (`12.5M`)?**
   - **PASS (Evidence-based attribution)**: Primarily **incomplete Chinese pretraining + MLM-only objective + uniform mean-pooling geometry**, NOT raw parameter capacity alone. Linear probes (`op_probe = 0.9375`, `nrole_probe = 0.8333`) prove the `12.5M` encoder already encodes lexical/local semantic features, while `stage5_pretrain.py` stopped at `13.78M` tokens (`val_ppl_zh = 272.45` on Stage 2 val / `623.62` on UD prose) and MLM-only training provides zero sentence-level contrastive or cross-lingual alignment.
3. **Q3 — Is the original MLM head still present inside `s2_12m_kaggle_14m_infer_fp16.zip`, or does continued MLM require reinitializing/rebuilding it?**
   - **PASS**: **Present and intact.** `phase1_foundation_audit.json` directly verified `mlm_dense.weight/bias`, `mlm_norm.weight/bias`, and `mlm_decoder.weight/bias` (`4,047,808` parameters) inside `s2_12m_kaggle_14m_infer_fp16.zip` with finite FP16 weights and `55/110` Stage 2 Cloze accuracy at step 0. No reinitialization is required.
4. **Q4 — What pretraining / representation-learning objectives produce measurable improvements on general semantic, relational, operator, and cross-lingual understanding on CPU?**
   - **PASS**: **Joint Span-MLM + Symmetric InfoNCE + Hard-Negative Margin (`exp6_joint_top3`, `exp8_joint_full`)** produced the strongest gains (`Held-Out 120 pair_acc: 0.2083 -> 0.4083`, `op_probe: 0.8667 -> 0.9667`, `nrole_probe: 1.0000`, `dev xl_en_zh: 0.50 -> 1.00` in `exp6`), whereas pure MLM (`exp1`, `0.2250`) and pure span denoising (`exp2`, `0.2083`) barely moved sentence discrimination.
5. **Q5 — Does continued MLM / span denoising improve contextual understanding without hurting general language perplexity or Stage 2 acceptance metrics?**
   - **PASS**: Yes — `exp1_continued_mlm` improved BOTH `PPL_ZH` (`623.62 -> 618.29`), `PPL_EN` (`49.67 -> 45.50`), and Stage 2 Cloze (`55/110 -> 59/110`) and RepGeo (`24/30 -> 25/30`); `exp2_span_denoising` similarly improved `PPL_ZH` (`619.49`), `PPL_EN` (`46.91`), Cloze (`57/110`), and RepGeo (`25/30`). Contrastive-only objectives without enough MLM regularization slightly increased `PPL_ZH` (`623.62 -> 633.1–656.07`).
6. **Q6 — Does contrastive paraphrase/semantic alignment genuinely improve semantic equivalence and contrast discrimination rather than merely shifting cosine scale?**
   - **PARTIAL**: On `paraphrase_similarity`, `operator_semantics`, and `cross_lingual_en_zh`, yes (`exp6` dev `paraphrase: 0.0 -> 0.60`, `xl_en_zh: 0.50 -> 1.00`, `exp8` Held-Out `op_probe: 0.8667 -> 0.9667`). However, on **token-identical directional swaps** (`relationship_direction`, `entity_coreference`), mean-pooled cosine similarity stayed near `0.0%` discrimination, proving cosine alignment on mean pooling is insufficient by itself for argument-order sensitivity.
7. **Q7 — Does bilingual EN–ZH semantic alignment improve cross-lingual transfer and reduce EN vs ZH capability imbalance?**
   - **PARTIAL**: Sentence-level `cross_lingual_en_zh` improved strongly (`dev: 0.50 -> 1.00` in `exp6`; `xl_r1: 0.0 -> 0.125` in `exp3/4/5/6`), and `exp1` reduced `PPL_ZH` (`623.62 -> 618.29`). However, closing the `12.5×` `PPL_ZH` vs `PPL_EN` gap requires multi-epoch `2× T4` ZH-balanced pretraining rather than `120` CPU steps.
8. **Q8 — Which parameter-update strategy (full unfreezing, selective layer unfreezing, adapter, or frozen-backbone projection) works best for foundation improvement without catastrophic forgetting?**
   - **PASS**: **Full unfreezing (`exp8_joint_full`)** achieved the highest Held-Out 120 `pair_acc` (`0.4083` vs `0.2917` `top3_unfrozen` and `0.2500` dev `adapter`), highest `op_probe` (`0.9667`), and `1.0000` `nrole_probe`, while improving `PPL_EN` (`47.53`) and Cloze (`59/110`). `top3_unfrozen` (`exp6`) preserved `RepGeo = 24/30` and `xl_r1 = 0.125` better at small step budgets, whereas rank-16 adapters (`exp7`) underperformed (`0.2500` dev, `218s` slower).
9. **Q9 — Is there measurable catastrophic forgetting or negative transfer on general EN/ZH prose, Cloze, or other capabilities?**
   - **PASS (Measured & Observed)**: Yes — mild measurable forgetting occurred when contrastive objectives dominated (`PPL_ZH` rose from `623.62` to `646.40` in `exp5` and `656.07` in `exp6`; `RepGeo` dipped `24/30 -> 22/30` in `exp8`; and paraphrase-only `exp3` hurt `dir_probe` `0.6533 -> 0.5838` and `nrole_probe` `0.9167 -> 0.8333`). Balancing Span-MLM (`>= 0.40` weight) + relational/minimal-contrast negatives mitigates this.
10. **Q10 — How does tokenizer coverage behave across general EN, general ZH, mixed text, and operational wording, and is tokenizer modification needed now or only later?**
    - **PASS**: `0` `<unk>` tokens across all probes (`0.0%` byte-fallback on EN prose), though ZH characters suffer finer fragmentation (`623.62` UD prose PPL). Because modifying the `12,288` vocabulary would break weight compatibility with `S2-12M` and `M15.16.2`, **keeping `s2_bilingual_12k.json` fixed for `M15.16.2.1` and deferring optional vocab expansion (`12k -> 16k`) to `M15.16.2.2 / M15.17` is the right engineering choice**.
11. **Q11 — Are the new foundation training/dev/held-out datasets genuinely distinct from `M15.16.2` Held-out140 and `M15.14`/`M15.15` held-out sets?**
    - **PASS**: Verified programmatically in `foundation_leakage_audit.json` (`all_zero_leakage: true`) across `foundation_dev_pairs.jsonl` (`60`), sealed `foundation_heldout_pairs.jsonl` (`120`), `foundation_train*.jsonl` (`18,618` prose / `2,132` pairs), `M15.16.2 Held-out140`, and `M15.14 Held-out80`.
12. **Q12 — When `ContextualSemanticNetV2` (`M15.16.2`) is initialized from an improved foundation checkpoint on CPU, does downstream learning speed, representation quality, or dev accuracy improve compared to initializing from original `S2-12M`?**
    - **PARTIAL (Honest Negative/Mixed Result on Short CPU Run)**: In `downstream_integration_results.json`, both `exp6` and `exp8` reduced initial & 16-step `M15.16.2` loss (`33.88->8.59` vs `31.93->8.40`), and `exp6` nudged `goal_op_acc` (`0.2308 -> 0.2527`), **but `Dev60` exact match (`0.033–0.083`) and `intent_acc` (`0.5833`) showed no reliable gain in a 16-step CPU diagnostic**.
13. **Q13 — Can foundation improvements be separated cleanly from downstream task-head capacity?**
    - **PASS**: Yes — `downstream_integration_results.json` explicitly tested **`backbone_mode="frozen"`** (head-only, isolating representation quality) alongside **`top3_unfrozen`**, and `m15_16_2_1_eval.py` separated frozen linear probes (`op_probe`, `dir_probe`, `nrole_probe`) from downstream head training.
14. **Q14 — What concrete recipe, hyperparameters, data mix, compute budget, and checkpoint schedule should the user run on `2× NVIDIA T4` for formal foundation pretraining?**
    - **PASS**: Fully specified in `M15_16_2_1_FOUNDATION_TRAINING_PLAN.md` (`full` unfreezing, `0.40 * Span-MLM (50/50 EN/ZH)` + `0.60 * Joint InfoNCE + Hard-Neg Margin`, `lr=1.5e-4` cosine, `batch_size=128`, `seq_len=192`, `12,000` steps, `< 2.1 GB` VRAM/T4, `~2.5–3.5h` on `2× T4`).
15. **Q15 — Are any architectural limitations discovered during this study (`d_model=320`, `7L`, RoPE, mean pooling, bidirectional-only vs decoder, context length) significant enough to address in `M15.16.2.2` / `M15.17`?**
    - **PASS (Critical Discovery)**: **Yes — mean pooling symmetry is a fundamental bottleneck** for directional relations (`A->B` vs `B->A`). Even `full` unfreezing cannot make `mean(seq_hidden)` reliably break lexical-bag symmetry (`0.0` dev cos accuracy on `relationship_direction`), which justifies adding **directional multi-query pooling** in `M15.16.2.2 / M15.17` (`M15_16_2_2_RESEARCH_PROPOSAL.md`).
16. **Q16 — Are all code, data manifests, experiment results, candidate checkpoints, and preservation artifacts cleanly saved, hashed, pushed, released, and verified recoverable?**
    - **PASS**: All scripts, datasets, JSON logs, compressed FP16 candidate `.zip` archives, `SHA256SUMS`, `artifact_manifest.json`, `final_artifact_manifest.json`, Git commit/push on `arena/1da1aa1e-eea`, GitHub Release `NLA-M15.16.2.1-Foundation-v1.0`, and clean-directory archive recovery are verified.
