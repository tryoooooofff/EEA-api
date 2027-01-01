# NLA M15.16.2.13 — Kaggle Training Guide (`1.054B` Token Corpus)

## 1. Corpus & Frozen Model/Tokenizer Compatibility
- **Pretraining Shards**: `107` `uint16` binary shards (`train_shard_000.bin`..`train_shard_106.bin`) totaling **`1,054,008,355` (`1.054B`) tokens** (`1,496,826` exact `BOS=3..EOS=4` documents, `2.108 GB` binary shard footprint).
- **Frozen Tokenizer (`M15.16.2.12`)**: `nla_bilingual_spm32k.model` (`V=32,768`, SHA-256 `0ab21315b665b0847197dd08c248d445795d3495bd7b4e1913cae7d646dfe013`).
- **Frozen Architecture (`M15.16.2.12`)**: `NLAFoundationLM` (`configs/model_01b_exact104m.yaml`) = **`95,378,688`** unique parameters (`d_model=768`, `L=14`, `H=12`, `d_ff=1152` SwiGLU, tied embeddings).
- **Validation Shards (Validation-Only)**: `shards_val/val_{all,math,zh,en,science_code_logic}.bin` (`3,981,071` tokens, `5,338` documents).
- **Math SFT Corpus**: `../m15_16_2_12/shards_sft/` (`143,638` SymPy/Fraction-verified math problems, `24.53M` tokens).

## 2. How to Run on Kaggle (Recommended: Kaggle Dataset + Notebook)

### Step 1 — Package `shards_pretrain` and `shards_val` into a Kaggle Dataset
On your local machine (or after running the deterministic pipeline scripts):
```bash
cd eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_13
sha256sum -c M15_16_2_13_SHA256SUMS
# Upload `shards_pretrain/` (2.11 GB) and `shards_val/` (7.96 MB) as a private Kaggle Dataset, e.g. `nla-m15-16-2-13-corpus`.
```
> **Note on Sandbox Network Policy**: Because `uploads.github.com` is outside the sandbox outbound allowlist, large `2.11 GB` binary shards are excluded from Git via `.gitignore` and either packaged directly as a Kaggle Dataset or deterministically rebuilt from pinned sources using `scripts/m15_16_2_13_*.py` + verified against `M15_16_2_13_SHA256SUMS`.

### Step 2 — Run `nla_m15_16_2_13_kaggle_training.ipynb`
1. Upload `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_13/notebooks/nla_m15_16_2_13_kaggle_training.ipynb` to Kaggle (`Accelerator: GPU T4 x2` or `P100` or `L4`, `Internet: ON`, `Persistence: Files only`).
2. Attach your `nla-m15-16-2-13-corpus` dataset under `/kaggle/input/`. (If omitted, Cell 2 automatically falls back to deterministic pipeline recovery from pinned GitHub sources.)
3. Run Cells 1–6 sequentially. Cell 4 runs Stage-0 pretraining (`10,000` steps at `131,072` tokens/step = `~1.31B` token updates, ~`1.24` epochs over `1.054B` tokens) with automatic `checkpoint_latest.pt` resumption across 12h Kaggle sessions.
4. Cell 5 runs Stage-1/2 Mathematics SFT initialized from `checkpoint_best.pt`.

## 3. CPU Verification Summary
Verified locally (`reports/m23-uir/m15_16_2_13/cpu_smoke_verification.json`):
- Loaded all `107` shards (`1,054,008,355` tokens) via `MemmapPretrainDataset` + `NLAFoundationLM` (`95,378,688` params).
- Steps 1–2 (`val_all=10.4929`) -> atomic `checkpoint_latest.pt` save -> `--resume auto` Steps 3–4 (`val_all=10.4845`, `tokens_seen=512`), zero errors.
