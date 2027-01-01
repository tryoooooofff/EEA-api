# NLA M15.16.2.1 Formal Foundation Pretraining Plan (`2× NVIDIA T4` & `TPU v5e-8`)

## 1. Purpose & Model Identity Separation
This plan defines the **formal foundation pretraining phase** to be executed **exclusively by the user** on `2× NVIDIA T4` (`2 × 16 GB VRAM`, Kaggle/cloud) — NEVER by this CPU-only agent.
Strict identity separation is mandatory across all checkpoints:
- **`S2-12M` (Frozen Original)**: `eaa-agent-platform-infrastructure/training/nla/m23-uir/m14/stage2/checkpoints/s2_12m_kaggle_14m_infer_fp16.zip`
- **`M15.16.2` Baseline Task Model**: initialized from `S2-12M` (already preserved at `NLA-M15.16.2-v1.0`)
- **`M15.16.2.1` Foundation-Enhanced Encoder (`S2-12M-Foundation`)**: initialized from `S2-12M`, trained with the joint bilingual foundation objective below
- **`M15.16.2.2` / `M15.17` Downstream Task Model**: initialized from the formally trained `S2-12M-Foundation` checkpoint

## 2. Architecture & Exact Parameter Budget
Verified from `phase1_foundation_audit.json`:
- **Encoder (`BilingualTransformerEncoder`)**: `d_model=320`, `n_layers=7`, `n_heads=5`, `head_dim=64`, `ffn_hidden=896`, RoPE, `vocab_size=12,288` -> **`12,564,160` parameters**
- **Untied MLM Head (`mlm_dense`, `mlm_norm`, `mlm_decoder`)**: **`4,047,808` parameters** (confirmed preserved inside `s2_12m_kaggle_14m_infer_fp16.zip`)
- **Total Checkpoint Parameters**: **`16,611,968`**

## 3. Recommended Training Recipe (Based on Controlled CPU Ablations)
Our controlled CPU ablations (`exp0`–`exp8`) proved:
1. **Pure MLM (`exp1`) or pure Span Denoising (`exp2`)** improved EN/ZH prose perplexity (`zh: 623.62 -> 618.29`, `en: 49.67 -> 45.50`) but barely improved semantic pair discrimination (`0.2083 -> 0.2250` on Held-Out 120).
2. **Paraphrase-only alignment (`exp3`)** caused mild negative transfer on directional/numeric probes (`dir_probe: 0.6533 -> 0.5838`, `nrole_probe: 0.9167 -> 0.8333`) and worsened margin (`-0.0710 -> -0.0871`).
3. **Full-backbone joint multi-objective training (`exp8_joint_full`)** outperformed both `top3_unfrozen` (`exp6`: `0.2917`) and `adapter` (`exp7`: `dev 0.2500`) on Held-Out 120:
   - `pair_acc`: **`0.2083 -> 0.4083`** (+20.0 pp)
   - `operator_family_cv_acc`: **`0.8667 -> 0.9667`** (+10.0 pp)
   - `numeric_role_span_cv_acc`: **`0.9167 -> 1.0000`**
   - `mean_margin`: **`-0.0710 -> -0.0257`**

### Formal `2× NVIDIA T4` Hyperparameters & Schedule
- **Update mode**: Full backbone unfreezing (`16,611,968` trainable params) with cosine LR warmup (`5%` warmup -> peak `1.5e-4` -> min `1.5e-5`), AdamW (`betas=(0.9, 0.98)`, `weight_decay=0.01`, `grad_clip=1.0`).
- **Objective Mix**:
  - `0.40 * Span-MLM` (`50% ZH / 50% EN` balanced sampling over `foundation_train_prose.jsonl` + scaled open bilingual corpora, contiguous spans `3..6`, `mask_prob=0.18`, zero protected-token leakage)
  - `0.60 * Joint InfoNCE + Hard-Negative Margin` (`temp=0.08`, `margin=0.25`) over `paraphrase_similarity`, `operator_semantics`, `relationship_direction`, `entity_coreference`, `minimal_contrast`, and `cross_lingual_en_zh`.
- **Batching & Memory Budget on `2× T4` (16 GB each, FP16 AMP)**:
  - Micro-batch `32` per GPU × `2` GPUs × `seq_len=192`, `grad_accum=2` -> effective batch `128` (`~24k tokens/step`)
  - Peak FP16 + AdamW memory: `< 2.1 GB / 16 GB` per T4 (`<14%` VRAM utilization)
  - Target formal run: `12,000` steps (`~295M` tokens including multi-epoch contrastive + scaled bilingual UD/Wiki prose) -> estimated wall time **`~2.5–3.5 hours` on `2× T4`**
  - Checkpointing every `1,000` steps with full optimizer/RNG state + dev-only evaluation on `foundation_dev_pairs.jsonl` and `foundation_prose_val.jsonl`.

## 4. `TPU v5e-8` Feasibility Note
- **Feasible via `torch_xla` (PyTorch/XLA) with `bfloat16`**, static sequence padding (`seq_len=192`), and global `all_gather` InfoNCE across `8` TPU cores (`effective batch 256` -> `~3×` faster throughput than `2× T4`).
- Requires static-shape collation (avoiding variable per-batch max lengths) and XLA-safe gradient clipping; `2× T4` DDP requires zero code rewrite and is the immediate primary target.
