# NLA M15.16.2.2 Controlled CPU Experiment Plan

## 1. Strict CPU-Only Constraint
All experiments execute with `CUDA_VISIBLE_DEVICES=""` and `torch.cuda.is_available() == False`. The `S2-12M`, `Exp6`, and `Exp8` encoders remain **frozen** throughout all pooling architecture comparisons (no full-backbone pretraining on CPU).

## 2. Independent Evaluation Package (`Dev80` & Sealed `Held-out160`)
- **`foundation_direction_dev_80pairs.jsonl` (`80` pairs = `160` passages)**: Used for pooling head ablation & selection.
- **`foundation_direction_heldout_160pairs.jsonl` (`160` pairs = `320` passages)**: Disjoint domains & semantic families, SHA-256 sealed before experiments, evaluated **once** on frozen final candidates.
- Separate directional training set (`foundation_direction_train_pairs.jsonl`, disjoint entities/domains from both `Dev80` and `Held-out160`) for training the small pooling/relational heads (`~180–240` CPU steps, batch size `16`).

## 3. Experiment Matrix
1. **`exp0_mean_repro`**: Reproduce mean-pooling collapse & audit evaluation across `S2-12M`, `Exp6`, `Exp8`.
2. **`exp1_pooling_ablation` (Frozen `S2-12M` base)**: Compare A (Mean), B (BOS/EOS), C (Max), D (Single-Query Attn), E (Multi-Query K=4), F (Directional Multi-Query K=8), G (F + Ordered Relational Composition), H (Clause-Aware + G) on `Dev80`.
3. **`exp2_foundation_cross_check`**: Test the top architectures (`D`, `E`, `F`, `G`, `H`) across **all 3 frozen encoders** (`original_s2_12m`, `exp6_joint_top3`, `exp8_joint_full`) to separate pooling gains from checkpoint gains.
4. **`exp3_relational_consistency_ablation`**: Ablate role-span attention supervision and antisymmetric consistency loss on `G` and `H`.
5. **`exp4_bilingual_and_cross_sentence`**: Evaluate EN vs ZH vs Mixed vs Cross-Lingual vs Cross-Sentence vs Unseen-Verb subsets separately, plus `Held-out160` one-shot evaluation.
6. **`exp5_downstream_m16_2_integration`**: Connect the best directional pooling interface to a separate copy of `ContextualSemanticNetV2` (`M15.16.2`) for a small CPU diagnostic comparison (`baseline` vs `directional-augmented`) on `m15_16_2_dev_60q.jsonl` (`Held-out140` untouched).
