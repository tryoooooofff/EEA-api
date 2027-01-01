# NLA M15.16.2.2 Phase 1 Audit — Asset Recovery & Mean-Pooling Collapse Diagnosis

## 1. Preserved Asset & Environment Verification
- **Strict CPU-Only**: `CUDA_VISIBLE_DEVICES=""` verified; `torch.cuda.is_available() == False` (`torch 2.15.0+cu132`).
- **SHA-256 Hashes Verified (`100%` Match, Untouched Originals)**:
  - `s2_12m_kaggle_14m_infer_fp16.zip`: `a604e35aa81a7f8e70a94eebb6b10d0c2b1336a7cb7ac111d41f3e734e6fc037` (`33,255,247` B)
  - `s2_bilingual_12k.json`: `fbe3424c9418923896d1488cad9342a4c2ebc528eab921538b3022260c2c2a02` (`473,685` B)
  - `m15_16_2_1_exp8_joint_full_fp16.zip`: `15c22e11983aeb2b164f1d74d404e82a639c5de8c33c1b05b07a6df33d1a8ed3` (`30,447,510` B)
  - `m15_16_2_1_exp6_joint_top3_fp16.zip`: `1cd77a2f34988c87bafb0eb7084b338f7eafe0b239036ca616302c8cfa4d86db` (`30,447,471` B)
  - `foundation_heldout_pairs.jsonl` (historical M15.16.2.1 Held-out120): `f3d754bbcfa1473dd8dbd2eebe601a3698dbe892f2ea6327d011a31c20f48ee6` (`56,008` B)
  - `m15_16_2_heldout_140q.jsonl` & `m15_16_2_cpu_pilot_fp16.zip`: present and untouched.

## 2. Independent Reproduction of M15.16.2.1 Scores
Exact reproduction on `foundation_dev_pairs.jsonl` (`60`) and `foundation_heldout_pairs.jsonl` (`120`):
- **`frozen_s2_12m`**: Dev `0.1833` (margin `-0.0835`), Held-out `0.2083` (margin `-0.0710`).
- **`exp6_joint_top3`**: Dev `0.3667` (margin `-0.0556`), Held-out `0.2917` (margin `-0.0544`).
- **`exp8_joint_full`**: Dev `0.3667` (margin `-0.0285`), Held-out `0.4083` (margin `-0.0257`).
- **Evaluation Protocol Audit**: Scores `< 50%` are NOT from a binary class imbalance or reversed label bug; each M15.16.2.1 sample is a hard triplet `(anchor, paraphrase_pos, lexical_mirror_neg)` where `cos(anchor, paraphrase_pos) > cos(anchor, lexical_mirror_neg)` is tested. Because `negative` shares ~90–95% of tokens with `anchor` while `positive` is paraphrased, any lexical-overlap-dominated pooling scores below `50%` (`0.0%` on `relationship_direction`, `entity_coreference`, `minimal_contrast`).

## 3. Root-Cause Diagnosis of the Mean-Pooling Collapse (`mean_pooling_reproduction.json`)
Inspecting `"Dome Alpha transfers 30 filters to Dome Beta."` (`AB`) vs `"Dome Beta transfers 30 filters to Dome Alpha."` (`BA`) vs `"Dome Beta receives 30 filters shipped from Dome Alpha."` (`paraphrase`):
1. **No Implementation Bug**:
   - Padding masking max abs diff (`no_pad` vs `pad_to=64`): `2.6e-7` (`padding_leakage_detected: false`).
   - Special tokens do NOT dominate: `[BOS]` norm `16.28`, `[EOS]` norm `17.18`, content token mean norm `16.96`. Removing `[BOS]`/`[EOS]` yields `cos(AB, BA) = 0.998773` vs `0.998681` with specials.
2. **Symmetric Cancellation in Mean Pooling (The True Architectural Cause)**:
   - Token-level contextual hidden states (`seq_hidden`, Layer 7) **DO differ substantially** when `Alpha` and `Beta` swap roles:
     - `frozen_s2_12m`: **`mean_token_l2_diff = 4.4672`**, **`max_token_l2_diff = 18.5803`**!
     - `exp8_joint_full`: **`mean_token_l2_diff = 4.0989`**, **`max_token_l2_diff = 16.7065`**!
   - Yet **global mean pooling cancels ~91–92% of that difference** (`pooled_l2_diff = 0.3591`, **`cancellation_ratio = 0.0804`** for `frozen_s2_12m`; `0.0877` for `exp8_joint_full`), yielding **`cos(AB, BA) = 0.9987–0.9990`** even though `seq_hidden` carries strong positional/role divergence (`max Δ = 18.58`).
   - **Conclusion**: The Transformer encoder **already computes order- and role-sensitive contextual token states (`seq_hidden`)**, and global uniform mean pooling destroys that signal via positional symmetry cancellation (`∑ h_t / T`). Replacing mean pooling with **role-conditioned multi-query attention pooling + ordered relational composition** directly targets the verified bottleneck.
