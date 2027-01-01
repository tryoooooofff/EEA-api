# NLA M15.16.2.13 — Route A Pinned Reconstruction, Kaggle Dataset Packaging & Preflight Audit

**Date:** 2026-12-10 (`2026-11-28` workspace clock)  
**Branch:** `arena/1da1aa1e-eea` (`50c137fe06ec7912fccb97eab5b475ad9eba17e9`)  
**Status:** **Route A Packaged & Preflight-Verified (`full_training_launched: false`)**

---

## 1. Executive Summary

Because `.gitignore`-excluded binary shards (`.bin`, `.npy`, `.jsonl`) do not survive container resets and `uploads.github.com` blocked GitHub Release binary uploads, we audited end-to-end training readiness before any Kaggle pretraining run:

1. **Frozen Historical Integrity Preserved:** All `24/24` Git-tracked files in `m15_16_2_12/` (`M15_16_2_12_SHA256SUMS`) and all `15/15` Git-tracked files in `m15_16_2_13/` (`M15_16_2_13_SHA256SUMS`) remain untouched (`OK`).
2. **Root Causes of Non-Determinism & Kaggle Failure Identified & Resolved:**
   - *Floating branch drift:* `git ls-remote` across `98` M15.16.2.13 GitHub repos showed `35` moved upstream since `50c137f` (`63` unchanged). Unpinned M15.16.2.12 reconstruction matched only `18/49` `M15_16_2_12_SHA256SUMS` (`31/49` failed).
   - *NumPy 2.4.6 `.itemset()` regression:* `m15_16_2_12_acquire_sources.py` overwrote `deepmind_math_gen/.../polynomials.py` with `.itemset()`, collapsing `deepmind_math/calculus` (`2574 -> 0`) and `polynomials` (`10291 -> 3827`).
   - *Private-repo & GPU hazards in legacy notebook (`notebooks/nla_m15_16_2_13_kaggle_training.ipynb`):* Cell 2 ran unauthenticated `git clone` against private `tryoooooofff/EEA` (`isPrivate: true`), omitted `numpy` in fallback `pip install`, ran `sha256sum` inside a repo clone lacking gitignored shards, and assumed `AdamW(..., fused=True)` (fails on Kaggle P100 SM 6.0) and unguarded `nn.DataParallel` (`MICRO_BS = 8 * n_g` without OOM probing).
3. **Route A Pinned Kaggle Dataset Package Built (`m15_16_2_13/kaggle_dataset/`):**
   - Reconstructed from exact pinned commit SHAs (`50` M15.16.2.12 commits + `allenai/natural-instructions` `55a365637381` + `97` M15.16.2.13 repos across Waves 2–4D + Wave 5) via `m15_16_2_13_reconstruct_pinned_and_package.py`.
   - **Result:** `103` `uint16` pretraining shards (`1,016,559,654` tokens, `1,483,132` `BOS..EOS` docs), `82.88%` real (`842,528,542` tok) / `17.12%` synthetic verified (`174,031,112` tok), `26.32%` `zh + bilingual`, `0` `<unk>`, `0` `<pad>`, and `0` eval/val/SFT leaks across `5,150` stratified decoded documents.
   - `126/126` package files verified via `kaggle_dataset/SHA256SUMS`.
4. **Hardened Preflight & Trainer Validated (`m15_16_2_13/kaggle_preflight/`):**
   - Tested end-to-end against `kaggle_dataset/` via `m15_16_2_13_kaggle_preflight.py` (`preflight_report.json`).
   - Verified `2`-step pretrain -> atomic checkpoint save -> `--resume auto` -> `4`-step continuation (`val_all: 10.48379 -> 10.47429`, checkpoint SHA updated `2689bf8ff034ef02 -> fd6deeab315b8edd`).
   - **No full pretraining launched** (`full_training_launched: false`).

---

## 2. Route A Pinned Corpus Metrics (`m15_16_2_13/kaggle_dataset/`)

| Metric | Historical `50c137f` | Route A Pinned Package | Notes |
|---|---:|---:|---|
| Pretrain Shards (`uint16`) | `107` (`000..106`) | `103` (`000..102`) | Clean `BOS..EOS` framing, max id `< 32768`, `0` `<unk>`/`<pad>` |
| Pretrain Tokens | `1,054,008,355` | `1,016,559,654` | `>1.0B` tokens (`96.45%` of historical count; `99.09%` of docs) |
| Pretrain Documents | `1,496,826` | `1,483,132` | `82.88%` real / `17.12%` synthetic verified |
| Validation Split (`shards_val/`) | `3,981,071` (`5,338` docs) | `3,996,202` (`5,368` docs) | Strictly isolated (`val_all`, `val_en`, `val_zh`, `val_math`, `val_science_code_logic`) |
| M12 SFT Isolation (`deepmind_math`) | `143,638` (`24.53M` tok) | `143,638` (`24.54M` tok) | `calculus: 2574`, `polynomials: 10296` intact (patch preserved) |
| Frozen Tokenizer (`nla_bilingual_spm32k.model`) | `0ab21315...` | `0ab21315...` | Exact SHA-256 `0ab21315b665b0847197dd08c248d445795d3495bd7b4e1913cae7d646dfe013` |
| Frozen Model (`NLAFoundationLM`) | `95,378,688` params | `95,378,688` params | Verified via `count_parameters()["total_unique_params"]` |
| Stratified Contamination Scan | `0 / 5,005` leaks | `0 / 5,150` leaks | `0` eval/val/SFT leaks; `617` `val_overlap` docs filtered |
| Bundle Checksum Verification | — | `126 / 126 OK` | `kaggle_dataset/SHA256SUMS` (`__pycache__` excluded) |

### Domain & Language Breakdown (Route A Pinned)
- **Domains:** `math: 287,312,208` (`28.26%`), `general: 276,287,355` (`27.18%`), `science: 163,764,168` (`16.11%`), `code: 137,124,084` (`13.49%`), `logic: 132,723,211` (`13.06%`), `instruct: 19,348,628` (`1.90%`).
- **Languages:** `en: 748,973,165` (`73.68%`), `bilingual: 156,460,953` (`15.39%`), `zh: 111,098,370` (`10.93%`), `mixed: 27,166` (`<0.01%`). Total `zh + bilingual`: `26.32%`.
- **Note on 6 `EMPTY_SKIPPED` repos:** `math_comp`, `manim_zh`, `shorin_arch_zh`, `apache_iceberg`, `freecodecamp_curr_zh`, and `azure_arch_ml` yielded `0` docs in the pinned build identically to `M15_16_2_13_SOURCE_AND_LICENSE_REGISTER.csv` (`status=EMPTY_SKIPPED`). All `97/97` Wave 2–4D repos completed with `status=ok`.

---

## 3. Hardened Preflight & Trainer Fixes Caught During Real Execution

Running `m15_16_2_13_kaggle_preflight.py` against the packaged `kaggle_dataset/` caught and resolved four real runtime defects before Kaggle deployment:

1. **Parameter dict key mismatch (`KeyError: 'total'`):** `NLAFoundationLM.count_parameters()` returns `"total_unique_params"` (`95,378,688`), not `"total"`. Fixed in both `m15_16_2_13_kaggle_preflight.py` and `m15_16_2_13_train_kaggle.py`.
2. **CWD-relative path resolution (`resolve_path`):** `resolve_path` previously checked `base_dir` and `M13_DIR` before checking whether a CWD-relative path already existed, breaking `--tokenizer-model` when invoked from the repo root. Updated `resolve_path` to resolve existing CWD paths first.
3. **Checkpoint hashing peak RAM (`SIGKILL` under 3.8 GiB RAM):** `save_checkpoint_atomic` previously called `hashlib.sha256(path.read_bytes())`, loading the entire `~1.14 GB` optimizer+model checkpoint into RAM at once alongside active training state. Replaced with streaming 1 MB `file_sha256(path)` plus explicit `del payload; gc.collect()` (and `del ckpt; gc.collect()` after resume load).
4. **Subprocess memory isolation in preflight (`--_probe-only`):** Because importing `torch` in the parent preflight process holds ~1 GB RSS while spawning the smoke-test child `m15_16_2_13_train_kaggle.py`, `m15_16_2_13_kaggle_preflight.py` now executes GPU/CPU probes inside a short-lived `--_probe-only` subprocess that exits cleanly before the resume smoke test runs.

---

## 4. Measured Preflight Results (`preflight_report.json`)

> **Important Hardware Note:** This sandbox is **CPU-only** (`2` vCPUs, `3.84 GiB` RAM, `cuda_available: false`, PyTorch `2.15.0+cu132`, `8.05 GB` free disk). Kaggle T4 (`SM 7.5`, `16 GB` VRAM x2) or P100 (`SM 6.0`, `16 GB` VRAM) memory and throughput **cannot** be measured here and must be measured by running Cell 1–3 of `nla_m15_16_2_13_kaggle_preflight_and_train.ipynb` directly on Kaggle before setting `RUN_FULL_PRETRAIN = True`.

- **Dataset Audit (`kaggle_dataset/`):** `103` pretrain shards, `1,016,559,654` pretrain tokens, `1,483,132` docs, `3,996,202` `val_all` tokens, `zero_val_or_sft_in_pretrain: true`.
- **CPU Benchmark Probes (`fp32`, `single`):**
  - `seq=128, micro_bs=2, grad_ckpt=False`: `131.4 tok/s`, `1947.6 ms/step`, `last_loss=9.29173`
  - `seq=256, micro_bs=2, grad_ckpt=False`: `130.6 tok/s`, `3920.1 ms/step`, `last_loss=8.92678`
- **2-Step -> Resume -> 4-Step Smoke Verification (`seq=128, micro_bs=2, grad_accum=1`):**
  - Phase 1 (step 2): `val_all = 10.48379` (`ppl = 35731.52`), `checkpoint_latest.pt` SHA prefix `2689bf8ff034ef02`.
  - Phase 2 (`--resume auto`, step 4): resumed cleanly at `step=2, tokens_seen=512`, finished step 4 with `val_all = 10.47429` (`ppl = 35393.711`), updated SHA prefix `fd6deeab315b8edd`, `4/4` finite `metrics.jsonl` rows.

---

## 5. Deliverables & Next Steps

### Ready Artifacts
- **Kaggle Dataset Bundle (Route A):** `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_13/kaggle_dataset/` (`126/126` `SHA256SUMS` OK; `shards_pretrain/`, `shards_val/`, `tokenizer/`, `configs/`, `scripts/`, `manifests/`, `dataset-metadata.json`, `README.md`)
- **Hardened Kaggle Notebook & Scripts:** `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_13/kaggle_preflight/` (`nla_m15_16_2_13_kaggle_preflight_and_train.ipynb` — 5 cells, `nbformat`-validated; `m15_16_2_13_kaggle_preflight.py`, `m15_16_2_13_train_kaggle.py`, `m15_16_2_13_reconstruct_pinned_and_package.py`, `preflight_report.json`)
- **Route B (`~2.05B` tokens) Proposal (Not Executed / Separate):** `eaa-agent-platform-infrastructure/reports/m23-uir/m15_16_2_13/M15_16_2_13_ROUTE_B_SOURCE_EVALUATION.md`

### Recommended Next Actions
1. **Route A on Kaggle (Ready Now):** Upload `m15_16_2_13/kaggle_dataset/` as a Kaggle Dataset (`tryoooooofff/nla-m15-16-2-13-pretrain-1b`), attach it to `nla_m15_16_2_13_kaggle_preflight_and_train.ipynb`, run **Cells 1–3** (`RUN_FULL_PRETRAIN = False`) to capture real Kaggle T4/P100 VRAM & throughput probes, then set `RUN_FULL_PRETRAIN = True` in Cell 4.
2. **Route B (`+1.0B` tokens, Optional):** Review `M15_16_2_13_ROUTE_B_SOURCE_EVALUATION.md` for legal/license sign-off (`FineWeb-Edu` + `OpenWebMath` + `FineWeb-2 cmn_Hani` or gated `BAAI/CCI3-HQ`) before building any separate Route B external shards.
