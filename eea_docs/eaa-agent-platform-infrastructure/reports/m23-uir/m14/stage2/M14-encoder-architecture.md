# M14 Stage 2 — Stage 3: Modular `12M–24M` Bidirectional Language Encoder Architecture & Public Weights Audit

**Verified At (UTC):** `2026-11-29T16:27:29Z`  
**Implementation:** `training/nla/m23-uir/m14/stage2/bilingual_encoder.py` (`BilingualTransformerEncoder`)  
**Verification Script:** `training/nla/m23-uir/m14/stage2/stage3_verify_encoder.py`  
**Verification Artifact:** `training/nla/m23-uir/m14/stage2/artifacts/stage3_encoder_verification.json`

---

## 1. Architecture Design Rationale

Stage 1 demonstrated that E5's `~0.78M` trainable encoder (`d_model=80`, 1-layer BiGRU + 1-layer self-attention, `lang_dim=192`) hit a hard capacity ceiling on general bilingual language understanding (`~54.4%` Cloze, `66.7%` RepGeo). Stage 2 replaces that narrow encoder with a standalone, modular, GPU-ready **Bidirectional Transformer Encoder** (`BilingualTransformerEncoder`) engineered specifically for bilingual ZH/EN language modeling AND downstream E5 structured intelligence integration:

1. **Pure Bidirectional Multi-Head Self-Attention (`is_causal=False`):** Uses PyTorch's fused `scaled_dot_product_attention` with explicit key-padding masks (`attention_mask = input_ids != pad_token_id`) and exact post-block pad zeroing so padding tokens contribute zero residual or pooling noise.
2. **Rotary Positional Embeddings (`RoPE`, `theta=10000`, `head_dim=64`):** Native `>=512` context window with dynamic cache extension beyond `512` and zero learned positional-table bloat.
3. **Pre-LayerNorm Residual Blocks + Scaled Residual Init (`1 / sqrt(2 * n_layers)`):** Guarantees stable gradient flow from step 0 without delicate post-LN divergence.
4. **Untied MLM Head (`d_model → GELU → LayerNorm → vocab_size`):** Explicitly decoupled (`mlm_decoder.weight` is a separate parameter tensor from `token_embedding.weight`) so backbone token hidden states `seq_hidden [B, T, D]` and masked mean-pooled states `pooled [B, D]` maintain clean semantic geometry rather than collapsing into raw output-logit geometry.

---

## 2. Candidate Comparison: `S2-12M` vs `S2-24M` (with `S2-12K` Vocabulary)

| Architectural Specification | **`S2-12M` (Primary Stage 2 Choice)** | **`S2-24M` (Extended GPU Candidate)** | Stage 1 E5 Encoder (Ref) |
|---|---:|---:|---:|
| Architecture Type | 7-Layer Pre-LN RoPE Transformer | 6-Layer Pre-LN RoPE Transformer | 1L BiGRU + 1L Self-Attn |
| Vocabulary Size (`S2-12K`) | `12,288` | `12,288` | `2,172` (`T5`) |
| Hidden Dim (`d_model`) | `320` | `512` | `80 → 192` |
| Transformer Layers (`n_layers`) | `7` | `6` | `1` |
| Attention Heads (`n_heads` × `head_dim`) | `5 × 64` | `8 × 64` | `4 × 48` |
| FFN Inner Dim (`ffn_dim`, GELU) | `1,280` (`4.0×`) | `1,792` (`3.5×`) | — |
| Native Context Length (`max_seq_len`) | `512` (RoPE extensible) | `512` (RoPE extensible) | `160` |
| Embedding Params (`emb + emb_norm`) | `3,932,800` | `6,292,480` | `173,760` |
| Transformer Backbone Params | `8,631,360` | `17,340,928` | `~605,000` |
| **Total Encoder Params (Inference)** | **`12,564,160` (`12.56M`)** | **`23,633,408` (`23.63M`)** | `~0.78M` |
| Untied MLM Head Params | `4,047,808` | `6,567,424` | `~456,000` |
| **Total Pretraining Params** | **`16,611,968` (`16.61M`)** | **`30,200,832` (`30.20M`)** | `~1.23M` |
| Measured CPU Throughput (`L=256, B=4`) | **`1,331.8 tok/s`** | `881.7 tok/s` | — |
| Measured Peak RSS (`L=512, B=4`) | **`2,689 MB`** | `3,258 MB` | — |
| Resumable Checkpoint Size (`Model+AdamW`) | **`190.2 MB`** | `345.6 MB` | — |

**Selection Decision:** **`S2-12M`** (`12.56M` encoder, `16.61M` pretraining) is selected as the primary Stage 2 model because it offers **16× more encoder capacity** than Stage 1 (`12.56M` vs `0.78M`), deep 7-layer syntactic/semantic compositionality, **`+51%` faster CPU pilot training**, and safe memory headroom under the `3.85 GiB` sandbox RAM ceiling. **`S2-24M`** (`23.63M` encoder) is fully implemented, verified, and packaged with identical API and GPU training configs for future external GPU scaling.

---

## 3. Automated Architectural & Sanity Verification Results

Both `S2-12M` and `S2-24M` passed `100%` of live verification tests (`stage3_verify_encoder.py`):

| Verification Test | `S2-12M` Result | `S2-24M` Result | Verdict |
|---|---|---|---|
| Multi-length forward (`L = 64, 256, 512`) finite check & exact zeroing of pad positions | All finite; exact `0.0` at pads | All finite; exact `0.0` at pads | **PASS** |
| **Padding Invariance** (same bilingual input padded to `48` vs `192`) | `max_diff = 0.00e+00` (`seq` & `pooled`) | `max_diff = 7.15e-07` | **PASS** |
| **Bidirectionality Proof** (mutating last token shifts token-1 hidden state) | `delta = 0.02277` (`>1e-4`) | `delta = 0.026` (`>1e-4`) | **PASS** |
| **Untied MLM Head Pointer Check** (`mlm_decoder.weight != token_embedding.weight`) | Distinct tensors (`True`) | Distinct tensors (`True`) | **PASS** |
| **Real Bilingual Batch MLM Overfit (`60` steps, `lr=1e-3`)** | `9.5001 → 0.5477 → 0.0039` (`7.1s`) | `9.49 → 0.0006` (`13.2s`) | **PASS** |
| **Checkpoint Save + Reload Exact Recovery** (`model + optimizer + config`) | `logits_diff = 0.0`, `hidden_diff = 0.0` | `logits_diff = 0.0`, `hidden_diff = 0.0` | **PASS** |

---

## 4. Public Pretrained Encoder Weights Legal, Sizing & Availability Audit

We audited candidate public pretrained encoder weights honestly (without fabricating weights or calling external LLM APIs):

| Public Candidate | License | Params | Bilingual ZH+EN? | Fits `12M–24M`? | Atomic `T5_MATH_SYMBOLS`? | Loadable in Sandbox? | Decision |
|---|---|---:|:---:|:---:|:---:|:---:|---|
| `google-bert/bert-base-multilingual-cased` | `Apache-2.0` | `177.9M` | Yes | **No** (`7.4×`) | No | **No** (`huggingface.co` blocked) | Rejected |
| `distilbert/distilbert-base-multilingual-cased` | `Apache-2.0` | `134.7M` | Yes | **No** (`5.6×`) | No | **No** (egress blocked) | Rejected |
| `FacebookAI/xlm-roberta-base` | `MIT` | `278.0M` | Yes | **No** (`11.6×`) | No | **No** (egress blocked) | Rejected |
| `hfl/chinese-macbert-base` | `Apache-2.0` | `102.3M` | No (ZH-centric) | **No** (`4.3×`) | No | **No** (egress blocked) | Rejected |
| `huawei-noah/TinyBERT_General_4L_312D` | `Apache-2.0` | `14.4M` | **No** (EN-only) | Yes | No | **No** (egress blocked) | Rejected |
| **`Custom S2-12M / S2-24M` (This Stage 2 Build)** | **MIT / Project-owned** | **`12.56M / 23.63M`** | **Yes** | **Yes** | **Yes (`30/30` atomic)** | **Yes (local + GPU-ready)** | **SELECTED** |

**Conclusion:** No publicly available pretrained checkpoint simultaneously satisfies `(a)` `12M–24M` size, `(b)` balanced ZH+EN vocabulary, `(c)` atomic `T5_MATH_SYMBOLS` + E5 `<num_0..7>` compatibility, and `(d)` sandbox egress availability. Training our sovereign `S2-12M` / `S2-24M` architecture from scratch (with compositional E5 embedding warm-start capability) is the cleanest, legally unambiguous path.
