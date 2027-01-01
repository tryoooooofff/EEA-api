# NLA M15.16.2.1 Controlled CPU Experiment Plan

## 1. Hypotheses Tested (Driven by Phase 1 & Phase 2 Baseline Findings)
Phase 1 and Phase 2 uncovered three critical weaknesses in frozen `S2-12M`:
1. **Bag-of-words / surface-order collapse in pooled embeddings**: `relationship_direction` (`A->B` vs `B->A`) and `entity_coreference` (`former->latter` vs `latter->former`) have `cos(anchor, neg) = 0.9994` (`0.0%` discrimination), and `minimal_contrast` has `-0.1919` margin (`cos_neg = 0.9174 > cos_pos = 0.7254`).
2. **Cross-lingual EN–ZH disconnect**: `mean_cos_pos = 0.3326`, `cross_lingual_r1 = 0.0%`, `MRR = 0.1427`.
3. **Chinese MLM perplexity deficit**: `val_ppl_zh = 623.62` vs `val_ppl_en = 49.67` on UD prose.

## 2. Controlled CPU Experiment Matrix (Strict CPU-Only, `CUDA_VISIBLE_DEVICES=""`)
Every experiment initializes from a clean copy of `s2_12m_kaggle_14m_infer_fp16.zip` (never overwriting the original) and evaluates on **`foundation_dev_pairs.jsonl` (`60` pairs)** + **`foundation_prose_val.jsonl` (`400` EN/ZH sentences)** + **`m14_stage2_acceptance_v1.json` (`110` Cloze + `30` RepGeo)**:

1. **`exp0_frozen_baseline`**: Frozen original `S2-12M`.
2. **`exp1_continued_mlm`**: ZH-balanced continued MLM (`50% ZH / 50% EN`, `15%` 5-mode masking, `120` steps, `top3_unfrozen`).
3. **`exp2_span_denoising`**: Longer contiguous span denoising (`span 3..6`, `20%` masking targeting clauses/verbs/entities, `120` steps, `top3_unfrozen`).
4. **`exp3_paraphrase_alignment`**: Symmetric InfoNCE + hard-negative margin over paraphrase & operator pairs (`120` steps, `top3_unfrozen`).
5. **`exp4_relational_learning`**: Entity-direction & minimal-pair contrastive + margin loss (`120` steps, `top3_unfrozen`).
6. **`exp5_cross_lingual`**: Sentence-level EN–ZH InfoNCE over `UD_PUD` parallel pairs + operational equivalents + ZH-balanced MLM regularizer (`120` steps, `top3_unfrozen`).
7. **`exp6_joint_top3`**: Joint multi-objective (`0.35 * span_mlm_zh_balanced + 0.65 * contrastive_relational_xling`, `160` steps, `top3_unfrozen`, plus `--resume` recovery verification).
8. **`exp7_joint_adapter`**: Same joint objective with **lightweight rank-16 residual adapters** (`frozen` S2-12M weights + trainable adapters) to compare adapter vs selective layer unfreezing (`160` steps).
9. **`exp8_joint_full`**: Same joint objective with **full backbone unfreezing** (`160` steps, lower LR `1.5e-4`) to test catastrophic forgetting vs adaptation capacity.
