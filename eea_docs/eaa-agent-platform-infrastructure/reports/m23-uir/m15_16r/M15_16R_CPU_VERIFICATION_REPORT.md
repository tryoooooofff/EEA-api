# M15.16R Environment & CPU Verification Report

## 1. Python Environment Status
- **Original Environment (`/tmp/venv_m15_16`)**: **NOT RECOVERED** (absent from `/tmp`; system `/usr/bin/python3` is `3.11.2` with no `torch`).
- **Newly Created CPU Recovery Environment (`/tmp/venv_m15_16r`)**:
  - Explicitly documented as a **new recovery environment** (NOT the original `/tmp/venv_m15_16`).
  - Installed from `pypi.org`: `torch 2.15.0+cu132`, `numpy 2.4.6`, `sympy 1.14.0`, `tokenizers`, `scipy`, `pyyaml`.
  - **Resource Policy Check**: `CUDA_VISIBLE_DEVICES=""` enforced; `torch.cuda.is_available() == False`. Zero GPU/TPU initialization.

## 2. Clean-Directory Restoration & CPU Verification (`m15_16r_verify_recovery.py`)
Because `0 / 16` M15.16 files were recoverable, CPU verification could only run on the **`11 / 11` surviving prerequisite assets**:
- **Clean Temp Restore Dir**: `/tmp/m15_16r_restore_sim_*`
- **`s2_12m_kaggle_14m_infer_fp16.zip` SHA-256 Match**: `True` (`a604e35aa81a7f8e70a94eebb6b10d0c2b1336a7cb7ac111d41f3e734e6fc037`)
- **`s2_bilingual_12k.json` SHA-256 Match**: `True` (`fbe3424c9418923896d1488cad9342a4c2ebc528eab921538b3022260c2c2a02`, `vocab_size=12,288`)
- **`BilingualTransformerEncoder` CPU Load & Forward Pass**:
  - `s2_encoder_params`: `16,611,968` (encoder + untied MLM head)
  - `seq_hidden_shape`: `[1, 42, 320]`, `pooled_shape`: `[1, 320]`
  - `cpu_load_and_encode_ms`: `273.2 ms`
- **`ContextualSemanticNetV2` / M15.16 Pipeline**: **`NOT VERIFIED (BLOCKED)`** (`m15_16_model.py`, `m15_16_dataset.py`, `m15_16_losses.py`, `m15_16_train_ddp.py`, `m15_16_eval.py`, `m15_16_infer_export.py`, `m15_16_verification.py` not present).
