# NLA M15.16.2.3 Foundation Training Proposal (Future User-Authorized `2× T4` Run)

**Authorization Status**: **PROPOSAL ONLY — STRICTLY CPU-ONLY WORK COMPLETED. NO GPU OR TPU WAS ACCESSED OR BENCHMARKED.**

## 1. Recommended Architecture & Starting Checkpoint
- **Recommended Pooling / Representation Architecture**: **`H2_clause_antisym_direct` + `DirectionalFoundationInterface`** (combining `PretrainedValueCrossAttn` with `K=8` role queries, 1-layer local contextualizer, clause-level cross-attention, antisymmetric directional slots `h_src - h_tgt` & `h_subj - h_obj`, and `RoleAlignedPairHead` cosine-alignment features, while preserving full `seq_hidden [B, T, 320]` for downstream `M15.16.2` pointers).
- **Best Starting Checkpoint**: **`M15.16.2.1 Exp8 Joint Full` (`m15_16_2_1_exp8_joint_full_fp16.zip`)** as primary initialization (`Held-Out 120 pair_acc = 0.4083`, `op_probe = 0.9667`, `nrole_probe = 1.0000`, highest `A_mean` `cos_auc = 0.3229` on `Dev80`, and highest `Blind160_v2` EN `cos_acc = 0.6615` under `H2`), paired with **`Original S2-12M`** as an immutable control run.
- **Why `Exp8` over `Exp6`**: `Exp8` unblocked lower RoPE/embedding layers (`0..3`), yielding stronger semantic probe separability and better synergy with `H2` on unseen-verb blind pairs (`0.6615` vs `0.5077` EN `cos_acc`).

## 2. Recommended Encoder Freezing Strategy & Multi-Stage Schedule
1. **Stage A — Joint Foundation Pretraining (Full Backbone Unfrozen, `12,000` steps)**:
   - Unfreeze all `16,611,968` `S2-12M` parameters + `DirectionalFoundationInterface` (`~1.1M` params).
   - **Why full unfreezing is mandatory**: M15.16.2.2 proved that freezing the backbone restricts a pooling head's ability to generalize passive/active verb-voice roles to unseen verbs and Chinese/mixed text.
2. **Stage B — Downstream `M15.16.2` Integration (`top3_unfrozen` -> `full` curriculum)**:
   - Initialize `ContextualSemanticNetV2Directional` from Stage A's checkpoint; train `head + dir_iface` for 1 epoch (`top3_unfrozen`), then unfreeze full backbone with `5×` lower backbone LR (`3e-5` backbone vs `3e-4` head).

## 3. Recommended Losses & Bilingual Data Mix
- **Span-MLM Regularizer (`0.35`)**: `50% ZH / 50% EN` balanced UD + open CC-BY-SA prose, contiguous spans `3..6`, `mask_prob=0.18` (prevents catastrophic forgetting and closes the `623.62 -> <60` ZH PPL gap).
- **Direction-Aware Contrastive + Margin Loss (`0.35`)**: Symmetric InfoNCE + hard negative margin on diverse multi-verb active/passive paraphrases vs reversed-direction & minimal-contrast pairs (`>= 10` verb families per language, balanced `50% EN / 35% ZH / 15% Mixed & EN-ZH`).
- **Role-Span Attention Supervision (`0.15`)**: Masked NLL encouraging `subject, object, source, target, operator, condition, numeric` attention mass `>= 0.80`.
- **Antisymmetric Relational Consistency (`0.15`)**: Enforces `cos(r_st(A->B), r_st(B->A)) <= -0.35` on `(h_src - h_tgt)` while keeping `cos(r_st(active), r_st(passive)) >= 0.80`.

## 4. Estimated `2× NVIDIA T4` Resource Budget (Estimates Only — Not Measured)
- **Estimated VRAM (`FP16 AMP`, micro-batch `32`/GPU, `seq_len=192`, `~17.7M` params)**: `~2.4–3.2 GB / 16 GB` per T4 (estimated, well within 16 GB).
- **Estimated Duration (`12,000` steps, `grad_accum=2`)**: `~3.0–4.5 hours` on `2× T4` (estimated).
- **Risks**: (1) Verb-template overfitting if contrastive dataset lacks diverse passive/active verbs; (2) Chinese under-training if ZH prose/pair sampling drops below `40%`; (3) Over-weighting directional difference `(h_src - h_tgt)` at the expense of `condition` or `operator` distinctions.

## 5. Formal Acceptance Criteria (Gated Before Downstream Promotion)
1. Sealed `Held-out160` & `Blind160_v2`: `cos_roc_auc >= 0.85`, `direction_3way_acc >= 0.80`, `reversal_mean_cos <= 0.15`, `paraphrase_mean_cos >= 0.75`.
2. Bilingual balance: Both `EN` and `ZH` `cos_acc >= 0.75`, `val_ppl_zh <= 80` (`foundation_prose_val.jsonl`).
3. Downstream `M15.16.2`: Beat baseline `S2-12M`-initialized `ContextualSemanticNetV2` on `Dev60` and single-shot `Held-out140` exact match without regression on `Normal` or `Thinking` modes.
