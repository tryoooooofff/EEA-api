# NLA M15.16.2.12 — Kaggle Training Guide (0.1B Foundation Model)

## 1. Architecture & Parameter Reconciliation (`0.1B` / `104.2M` Spec)
Following `M15_16_2_11_01B_MODEL_ARCHITECTURE_SPEC.md`:
- **Model Class**: `NLAFoundationLM` (`scripts/nla_foundation_model.py`) — Causal Decoder-Only Transformer with Pre-RMSNorm (`eps=1e-6`), Rotary Position Embeddings (`RoPE`, `base=10000`, NTK-extendable to `8192`), SDPA causal attention (auto-dispatches FlashAttention/MemEff on CUDA), SwiGLU MLP, and tied embedding/LM head (`V=32,768`, `d_model=768`, `L=14`, `H=12`, `hd=64`).
- **Parameter Reconciliation**:
  - `configs/model_01b_exact104m.yaml` (**Default**): `d_ff = 1152` (SwiGLU 3-matrix `W_gate, W_up, W_down`) -> `25,165,824` tied embedding + `70,210,560` transformer layers + `768` norm + `1,536` Stage-0 numeric-aux head = **`95,378,688` (`95.38M`)** Stage-0 LM core, leaving **`~8.82M`** budget for Stage-2 PredMathIR/grounder/AWM-DAG/OOF heads to hit **`104.20M` total system parameters** (`M15_16_2_11` spec).
  - `configs/model_01b_dff2048.yaml` (**Optional Wide FFN**): literal `d_ff = 2048` with 3-matrix SwiGLU -> **`124.28M`** LM core.

## 2. How to Run on Kaggle (Recommended 2 Options)

### Option A — Direct GitHub Release Fetch Inside Kaggle Notebook (Internet ON)
1. Upload `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_12/notebooks/nla_m15_16_2_12_kaggle_training.ipynb` to Kaggle Notebooks (`Accelerator: GPU T4 x2` or `P100` or `L4`, `Internet: ON`, `Persistence: Files only` or `Variables and Files`).
2. Run Cells 1–6 sequentially. Cell 2 automatically clones `tryoooooofff/EEA` (`arena/1da1aa1e-eea`), downloads the `NLA-M15.16.2.12-Foundation-v1.0` Release archives (`shards_pretrain`, `shards_val_and_tok`, `shards_sft`, `M15_16_2_12_SHA256SUMS`), unpacks them, and runs `sha256sum -c M15_16_2_12_SHA256SUMS`.
3. Do **not** store Kaggle API credentials or tokens inside notebooks or the Git repository.

### Option B — Attached Kaggle Dataset (Offline / Zero-Wait Multi-Session Resume)
1. Download the 3 release tarballs once, unpack into a Kaggle Dataset (`nla-m15-16-2-12-foundation`), and attach it to your Kaggle Notebook under `/kaggle/input/`.
2. Cell 2 automatically detects `/kaggle/input/**/shards_pretrain` and skips downloading.

## 3. Dynamic Hardware Auto-Tuning & Checkpointing
`m15_16_2_12_train_foundation.py` detects CUDA/CPU/VRAM/bf16 dynamically:
- **Kaggle T4 (15 GB) / P100 (16 GB)**: Uses `fp16 + GradScaler`, `grad_checkpoint=True`, `seq_len=1024`, `micro_batch_size=8`, `grad_accum=16` (`131,072` tokens/step).
- **Kaggle 2x T4**: Automatically wraps with `DataParallel` and scales micro-batch across GPUs.
- **24 GB+ GPUs (L4 / A100)**: Supports `bf16` + `seq_len=2048`.
- **Session Resume Across 12h Limits**:
  - Writes atomic `/kaggle/working/nla_m15_16_2_12_pretrain/checkpoint_latest.pt` (full model, optimizer, GradScaler, step, tokens_seen, best_val_loss, RNG states) every `save_every` steps and stops cleanly at `--max-minutes 640` (10h 40m).
  - Lightweight weights-only `checkpoint_best.pt` (~381 MB) is updated whenever `val_all` improves, avoiding `/kaggle/working` 20 GB disk exhaustion.
  - To continue in a new Kaggle session, save output as a Kaggle Dataset or preserve `/kaggle/working` and re-run Cell 4 with `--resume auto`.

## 4. Recommended Training Schedule & Shortfall Augmentation
- **Stage 0 Pretraining (`configs/train_pretrain_kaggle.yaml`)**: `4,000` steps at `131,072` tokens/step = **`524.3M` token updates** (~`3.45` epochs over the `151.81M`-token corpus), `lr=4e-4 -> 4e-5` cosine, `warmup=200`, auxiliary numeric-boundary weight `0.02`.
- **Stage 1/2 Mathematics SFT (`configs/train_sft_kaggle.yaml`)**: Initializes from `checkpoint_best.pt` and trains `2,500` steps with prompt loss-masking (`labels[:prompt_len] = -100`) on the **`143,638` SymPy/Fraction-verified math problems** (`lr=5e-5 -> 5e-6`).
- **Scaling Beyond the `151.81M`-Token Sandbox Corpus**: Before full `1B`–`2B` pretraining, merge external permissive HuggingFace datasets on a full-network machine/Kaggle (`OpenWebMath`, `FineWeb-Edu`, `CCI3-HQ` / `CulturaX` filtered permissive ZH, `Hendrycks MATH` train) using `scripts/m15_16_2_12_clean_and_dedup.py` and `scripts/m15_16_2_12_shard_corpus.py` with the frozen `tokenizer/nla_bilingual_spm32k.model`.

## 5. Local CPU Smoke Verification Results
Verified end-to-end (`reports/m23-uir/m15_16_2_12/cpu_smoke_verification.json`):
- **Pretrain Steps 1–2 -> Resume Steps 3–4**: Exact parameter count `95,378,688`, resumed cleanly at `step=2, tokens_seen=512, best_val=10.5238`, improved `val_all` `10.5238 -> 10.4702`.
- **SFT Init-From `checkpoint_best.pt` Steps 1–2**: Loaded pretrain weights cleanly, ran prompt-masked SFT loss on `sft_tokens.bin`, `val_all = 10.4569`.
