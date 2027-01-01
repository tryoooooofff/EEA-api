# NLA M15.16.2.1 Foundation Audit — S2-12M Architecture & Original Pretraining

- **Branch / Starting Commit**: `arena/1da1aa1e-eea` / `0ad4a40a79cfbacf51a5661fbaa0ec95ac7b00e3`
- **Resource Compliance**: `CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`
- **Verified Starting Files**:
  - `s2_12m_kaggle_14m_infer_fp16.zip` (`33,255,247` bytes, SHA-256 `a604e35aa81a7f8e70a94eebb6b10d0c2b1336a7cb7ac111d41f3e734e6fc037`, **EXACT MATCH**)
  - `s2_bilingual_12k.json` (`473,685` bytes, SHA-256 `fbe3424c9418923896d1488cad9342a4c2ebc528eab921538b3022260c2c2a02`, **EXACT MATCH**)

## 1. Documented Architecture Facts (Inspected Directly from Code & Checkpoint)
- **Model Class**: `BilingualTransformerEncoder` (`bilingual_encoder.py`) — pure bidirectional self-attention Transformer encoder (no causal mask).
- **Dimensions**: `d_model = 320`, `n_layers = 7`, `n_heads = 5` (`head_dim = 64`), `ffn_dim = 1280`, `max_seq_len = 512`, `RoPE theta = 10000.0`.
- **Parameters**:
  - Encoder (`token_embedding` + `emb_norm` + `7` layers + `final_norm`): **`12,564,160`** (`embedding = 3,932,800`, `transformer = 8,631,360`).
  - Untied MLM Head (`mlm_dense` + `mlm_norm` + `mlm_decoder`, **present in checkpoint**!): **`4,047,808`**.
  - Total checkpoint parameters: **`16,611,968`** (stored in `['torch.float16']`).
- **Special Tokens & Vocabulary (`V = 12288`)**:
  - `IDs 0..24` (`<pad>=0`, `<unk>=1`, `<bos>=3`, `<eos>=4`, `<mask>=20`, `<num_0..7>`, unit/rate/corr tags), followed by atomic math/unit symbols (`km/h`, `°C`, `≤`, `≥`, `%`, etc.), `256` lossless UTF-8 byte tokens (`<b_00>..<b_ff>`), and BPE merges.
  - **Chinese/English Support**: Zero `<unk>` tokens across all EN/ZH/Mixed/symbol probes (`unk_tokens = 0`), lossless byte fallback for rare CJK characters (observed `0.0%` byte-fallback rate on dense Chinese operational prose vs `0.0%` on English prose).

## 2. Documented Original Pretraining Objectives (Not Inferred)
From `s2_masking.py`, `stage5_pretrain.py`, and `kaggle_offline_cpu_14m_verified_results.json`:
1. **Symbol-Protecting Bidirectional MLM (`15%`, 80/10/10)**: 5-mode mixture (`random_token 25%`, `span_mask 2..4 25%`, `zh_whole_word 1..3 20%`, `en_whole_word 20%`, `mixed_boundary 10%`), strictly protecting special tokens and atomic math symbols (`labels = -100`).
2. **Unsupervised SimCSE Dropout-Pair Contrastive Loss**: `simcse_weight = 0.35`, `simcse_every = 4`, `temperature = 0.07` on masked-mean `pooled [B, 320]`.
3. **Actual Pretraining Compute**: `4,332` steps, `13,781,745` tokens seen (`27.56%` of 50M target), **`seq_len = 128`** (shorter than architectural `max_seq_len = 512`).
4. **Documented Step-4332 Bottlenecks**:
   - **Severe EN/ZH asymmetry**: `val_ppl_en = 39.38` vs **`val_ppl_zh = 272.45`** (`6.9x` worse Chinese perplexity) and `val_ppl_mixed = 98.24`.
   - **Moderate representation isotropy & retrieval**: `retrieval_at_1 = 5/15 (33.3%)`, `loo_1nn_20 = 8/20 (40%)`, `effective_rank = 10.43 / 20`.
   - **Why continued pretraining & targeted semantic objectives are compatible**: Because the distributed FP16 checkpoint **already retains the exact untied `mlm_dense` + `mlm_norm` + `mlm_decoder` weights**, continued bidirectional MLM, span/clause denoising, paraphrase invariance, minimal-pair discrimination, relational binding, and EN-ZH alignment can warm-start directly from the full pretrained MLM+encoder state without re-initializing any vocabulary or output head!
