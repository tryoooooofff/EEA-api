# NLA M15.16.2.5 — Final Research, Engineering & Preservation Report

**Milestone:** `NLA M15.16.2.5` (Leakage-Free Cross-Fitted Adaptive Recurrent Working Memory & Zero-PyTorch Edge Runtime)  
**Date:** `2026-12-07`  
**Base Commit:** `2db70bf` (`NLA-M15.16.2.4-WorkingMemory-v1.0`)  
**Hardware / Compute Gate:** Strict CPU-only (`CUDA_VISIBLE_DEVICES=""`, `2` threads training / `1` core streaming inference)  
**Active Experimental Compute:** **`17,482.54 s` (`291.38` active CPU minutes, `30` logged runs)** — concluded prior to the optional `360`-minute stretch target per explicit user ~30-minute wrap-up constraint.

---

## 1. Executive Summary

M15.16.2.5 built a leakage-free zero-overlap bilingual role-grounding benchmark (`Train320 / Dev120 / Sealed200 / Blind160` + `ZhChallenge80`), repaired historical Stage-1 selection leakage, proved an empirical OOF leakage gradient (`1.0000` in-sample -> `0.8656` random -> `0.1969` entity-disjoint -> `0.0250` 4×4 strict grouped), and trained **`Cand E_v2` (`AdaptiveWMControllerV2`, `use_raw_seq_bridge=False`, `1,218,323` trainable params)** with calibrated adaptive stopping, targeted role revision, and verify-before-update gating:

1. **Zero-Overlap Unseen Generalization (`Cand E_v2` 3-Seed Mean vs Stage-1 `B_biaffine_span` 3-Seed Mean):**
   - **`Dev120`:** `0.1778 / 0.8207` vs `0.1389 / 0.7960` (**`+3.89 pp` EM `p=0.028`**, **`+0.0248` Core F1 `p=0.012`**; `s44 = 0.1917 / 0.8344`, `mean_iters = 1.875`).
   - **`ZhChallenge80` (0 overlap, independent Chinese/Mixed):** `0.1750 / 0.7676` vs `s43 Stage-1 0.0625 / 0.7200` (**`s44 = 0.2500 / 0.7970`, `+18.75 pp` EM, `15` corrected / `0` regressed**).
   - **One-Time Frozen `Sealed200`:** `0.1900 / 0.7737` vs `0.1450 / 0.7492` (**`+4.50 pp` EM `p=0.003`**, **`+0.0245` Core F1 `p=0.005`**; `mean_iters = 2.113`).
   - **One-Time Frozen `Blind160`:** `0.1896 / 0.7983` vs `0.1625 / 0.7765` (**`+2.71 pp` EM**, **`+0.0218` Core F1 `p=0.010`**; `mean_iters = 2.039`).
2. **Genuine Edge Deployment (`<= 256 MB` RAM & `< 100 MB` Storage):**
   - **Critical PyTorch Runtime Finding:** Bare `import torch` alone consumes `597.53 MB` `VmHWM` (`libtorch_cuda.so` `495.9 MB` + `libtorch_cpu.so` `427.6 MB`), causing `torch` subprocesses to fail strict OS `prlimit --as=512M` / `--data=512M` caps (`770.6 MB` FP32 / `796.3 MB` INT8 `VmHWM`), even though our models themselves add only `+173 MB`.
   - **Zero-PyTorch Pure-NumPy Edge Runtime (`m15_16_2_5_numpy_edge_infer.py`):** Exporting stripped FP16 (`27.63 MB`) and per-channel INT8 (`17.77 MB`) `.npz` bundles passes **hard OS `taskset -c 0 prlimit --as=268435456 --data=268435456` (`256 MB` cap!)** with **`VmHWM = 106.89 MB`**, **`86.10 MB` total deployable bundle** (`numpy + tokenizer + int8.npz`), **`0.0000` EM drop** (`Dev120 = 0.1917 / 0.8350`, `Zh80 = 0.2500 / 0.7968`), and **`36.4–41.6 ms/ex`** 1-core latency!
3. **Important Negative & Diagnostic Findings Preserved:**
   - **Verify Gate Conservativeness (`Cand D` vs `Cand E_v2`):** In Phase 8, `Cand D` (`use_verify=False`) scored `0.2500 / 0.8341` on `Sealed200` (`+16/-0`) and `0.2250 / 0.8152` on `Blind160` (`+11/-2`), outperforming `Cand E_v2` (`0.1900`, `+5..7/-1..3`)! Removing the `verify_probs >= 0.45` hard gate unlocks higher correction recall (`+16` vs `+5..7`) at only slight regression risk (`0–2`). Tuning/softening `verify` gating on `Dev120` is a prime target for `M15.16.2.6`.
   - **Unbounded Full-History RAM Explosion (`Cand F`):** `Cand F` scales structured RAM 10.6× from `288.6 KB` (`d=2`) to `3,054.9 KB` (`d=32`) while degrading accuracy (`0.1417 -> 0.1333`), whereas `Cand E` / `Cand E_v2` stays bounded at `~191.7 KB`.
   - **Fixed-Depth Degradation (`Cand B`):** Running all steps unconditionally degrades `Dev120` (`0.1583` at `d=2` -> `0.1250` at `d=32`, `29.20` iters).

---

## 2. Benchmark & Stage-1 Anchors (Phases 1–2)

| Split / Stage-1 Anchor | N | Frame EM | Avg Core F1 | Notes |
|---|---:|---:|---:|---|
| M15.16.2.4 Historical `B_biaffine_span` (3-seed, Dev120) | 120 | `0.3778` | `0.8803` | Contained template/entity & selection leakage |
| M15.16.2.5 Stage-1 `s43` (Zero-Overlap Dev120) | 120 | `0.1583` | `0.7917` | `en=0.1644`, `zh=0.1538`, `mixed=0.1250` |
| M15.16.2.5 Stage-1 `s44` (Zero-Overlap Dev120) | 120 | `0.1417` | `0.8237` | `en=0.1918`, `zh=0.0769`, `mixed=0.0000` |
| M15.16.2.5 Stage-1 `s45` (Zero-Overlap Dev120) | 120 | `0.1167` | `0.7725` | `en=0.1644`, `zh=0.0256`, `mixed=0.1250` |
| **Stage-1 3-Seed Mean (Dev120)** | 120 | **`0.1389`** | **`0.7960`** | Strict fixed-schedule, zero val leakage |

---

## 3. Architecture Ablations & Depth Scaling (Phases 3–4b, `Dev120`)

### 3.1 9-Row Controlled Ablation Matrix (`d=4`, `s43` Stage-1 init)

| Model / Ablation | Dev120 EM | Dev120 Core F1 | Corrected / Regressed | Mean Iters | Key Takeaway |
|---|---:|---:|---:|---:|---|
| `abl_5_no_raw_seq_bridge` (**-> `Cand E_v2`**) | **`0.1917`** | **`0.8214`** | **`+4 / -0`** | **`1.84`** | Dropping raw `seq_hidden` bridge prevents overfitting (`+2.5 pp` over `E_v1`) |
| `abl_1_no_retrieval` | `0.1667` | `0.8050` | `+2 / -1` | `1.94` | Retrieval raises Core F1 & correction yield |
| `abl_2_no_verify` | `0.1667` | `0.8096` | `+3 / -2` | `2.18` | Removing verify on `E_v1` raises regressions (`-2`) |
| `abl_3_no_role_targeting` | `0.1583` | `0.8108` | `+2 / -2` | `1.88` | Role targeting prevents off-target regressions |
| `abl_4_no_boundary_refine` | `0.1333` | `0.7763` | `+1 / -4` | `2.11` | **Severe collapse (`-4` regressions)** without local conv refinement |
| `abl_6_no_adaptive_stop` | `0.1583` | `0.8109` | `+1 / -1` | `3.78` | Doubles compute with worse EM |
| `abl_7_no_latent_state` | `0.1667` | `0.8140` | `+3 / -2` | `2.13` | GRU latent state stabilizes multi-step updates |
| `abl_8_random_oof_only` | `0.1583` | `0.7936` | `+0 / -0` | `1.72` | Leaky OOF yields dead controller (`0` edits) |
| `abl_9_in_sample_only` | `0.1667` | `0.7799` | `+1 / -0` | `1.65` | In-sample OOF under-corrects & degrades F1 |

### 3.2 `Cand E_v2` 3-Seed Summary (`Dev120` & `ZhChallenge80`)

- **`Cand E_v2 s43`:** Dev120 `0.1750 / 0.8234 (+2/-0)`, Zh80 `0.1125 / 0.7489 (+4/-0)`
- **`Cand E_v2 s44`:** Dev120 **`0.1917 / 0.8344 (+5/-1, it=1.875, wm_max=108<=128, 2.65ms/ex)`**, Zh80 **`0.2500 / 0.7970 (+15/-0)`**
- **`Cand E_v2 s45`:** Dev120 `0.1667 / 0.8044 (+2/-1)`, Zh80 `0.1625 / 0.7570`
- **3-Seed Mean (s43 init):** Dev120 **`0.1778 / 0.8207`**, Zh80 **`0.1750 / 0.7676`**
- **Full 3×3 Cross-Matrix (`Stage-1 s43..45` × `Cand E_v2 s43..45`, Phase 10):** Dev120 `0.1556 ± 0.0261 / 0.8177 ± 0.0215`, Zh80 `0.1403 ± 0.0656 / 0.7748 ± 0.0224`.

---

## 4. Calibration, Adversarial Cohorts & Multilingual Audit (Phases 5–7)

- **Phase 5 Platt Calibration (`Dev120` 5-fold CV, `s44`):** Stop ECE `0.3525 -> 0.0391`; Verify ECE `0.5979 -> 0.0481`. Learned+Calibrated stopper cuts mean iterations `2.733 -> 1.875` vs fixed threshold while reducing false escalation `0.5789 -> 0.4211`. Frozen thresholds: `tau_verify=0.45, tau_stop=0.55, tau_target=0.35`.
- **Phase 6 Adversarial & Preservation Cohorts (`Dev120`):**
  - `Group A` (Clean Preservation, `n=19`): **`18/19` (`0.9474`)** preserved (`it=1.47`).
  - `Group C` (Natural Boundary Errors, `n=95`): **`+5.26 pp` EM (`+5/-0`)**, `+0.0575` Core F1.
  - `Group E` (Underspecified/Omitted, `n=11`): `9/11` `REQUEST_CLARIFICATION` (`it=1.0`).
  - `Group F` (Cross-Sent Coref, `n=25`): `+8.00 pp` EM (`+2/-0`), `+0.0348` F1.
  - `Group G` (Adversarial Step-0 Swap+Noise, `n=120`): `+7.50 pp` EM (`+9/-0`), `+0.1431` F1.
  - `Group H` (Missing Role Trap, `n=4`): `3/4` `REQUEST_CLARIFICATION` (`it=1.0`).
- **Phase 7 `ZhChallenge80`:** `Cand E_v2 s44` improves `0.0625 -> 0.2500` (`+18.75 pp` EM, `+0.0770` F1, `+15/-0`): `+20 pp` on `zh_role_reversal`/`recipient`/`ba`, `+30 pp` on `cong_shoudao`/`bei`, `+20 pp` on `cross_sent`, `+10 pp` on `mixed`. M15.16.2.4 `ed_oof_s44` scored only `0.0125 / 0.6933 (0/4)`.

---

## 5. One-Time Frozen Zero-Leakage Evaluation (Phase 8)

Evaluated **once** with frozen Phase 5 config (`tau_verify=0.45, tau_stop=0.55, tau_target=0.35`):

| Model | Sealed200 EM / F1 (+fix/-reg, it) | Blind160 EM / F1 (+fix/-reg, it) |
|---|---:|---:|
| Stage-1 `B_biaffine_span` (3-seed mean) | `0.1450 / 0.7492` (`s43=0.1700`) | `0.1625 / 0.7765` (`s43=0.1688`) |
| `Cand B_fixed_d4` (`s43`) | `0.1950 / 0.7801 (+7/-2, it=3.72)` | `0.1938 / 0.8099 (+5/-1, it=3.89)` |
| `Cand C_compressed_only` (`s43`) | `0.1850 / 0.7977 (+7/-4, it=2.10)` | `0.2062 / 0.8052 (+6/-0, it=1.96)` |
| `Cand D_noverify` (`s43`) | **`0.2500 / 0.8341 (+16/-0, it=1.94)`** | **`0.2250 / 0.8152 (+11/-2, it=2.06)`** |
| **`Cand E_v2` (3-seed mean)** | **`0.1900 / 0.7737`** (`+4.50 pp p=0.003`, `it=2.11`) | **`0.1896 / 0.7983`** (`+2.71 pp`, `+0.0218 F1 p=0.010`, `it=2.04`) |
| `Cand E_v2 s43 / s44 / s45` | `0.1950 / 0.1850 / 0.1900` | `0.1875 / 0.1875 / 0.1938` |
| `Cand F_full_history` (`s43`) | `0.2500 / 0.8279 (+18/-2, it=2.33)` | `0.1938 / 0.8103 (+4/-0, it=2.24)` |

---

## 6. Edge Runtime, Quantization & Strict 512MB / 256MB Tests (Phase 9 & 9b)

### 6.1 PyTorch Runtime (`m15_16_2_5_phase9_edge_runtime.py`, 1 CPU Core)
- **Quantization (`Cand E_v2 s44`, `S2-12M + Stage-1 + Ctrl`):**
  - `FP32` (`77.20 MB` models): Dev120 `0.1917/0.8344` (`11.29 ms/ex`), Sealed200 `0.1850/0.7767`.
  - `INT8 Dynamic` (`32.72 MB` models, `-57.6%`): Dev120 `0.1750/0.8251` (`9.16 ms/ex`), Sealed200 `0.1800/0.7720` (`8.12 ms/ex`, **1.41× faster**).
  - `INT4 Weight-Only` (`15.27 MB` packed weights, `-80.2%`): Dev120 `0.1917/0.8286`, Sealed200 `0.1800/0.7775`.
- **1-Core `batch_size=1` Streaming Memory (`systemd-run` unavailable without D-Bus):**
  - `import torch` alone uses `597.53 MB` `VmHWM` (`libtorch_cuda.so` `495.9 MB` + `libtorch_cpu.so` `427.6 MB`), so `prlimit --as=512M`, `--as=1536M`, and `--data=512M` fail during `import torch` / tokenizer load. Full PyTorch streaming peaks at `770.61 MB` (`FP32`, `63.79 ms/ex`) / `796.25 MB` (`INT8`, `37.40 ms/ex`).

### 6.2 Zero-PyTorch Pure-NumPy Edge Runtime (`m15_16_2_5_numpy_edge_infer.py`)
- **Passes REAL HARD OS `taskset -c 0 prlimit --as=268435456 --data=268435456` (`256 MB` cap!) AND `512 MB` cap:**
  - `cand_E_v2_edge_fp16.npz` (`27.63 MB`): Dev120 `0.1917 / 0.8344`, Zh80 `0.2500 / 0.7970`, **`VmHWM = 106.87 MB`**, **`VmSize = 209.57 MB`**.
  - `cand_E_v2_edge_int8.npz` (`17.77 MB`): Dev120 **`0.1917 / 0.8350`**, Zh80 **`0.2500 / 0.7968`**, **`VmHWM = 106.89 MB`**, **`VmSize = 209.58 MB`**, `41.57 ms/ex` (`Dev120`) / `36.42 ms/ex` (`Zh80`), **total deployable bundle = `86.10 MB`** (`numpy 67.88 MB + tokenizer 0.45 MB + int8.npz 17.77 MB`, `< 100 MB` vs `1 GB` limit!).

---

## 7. Data Scaling, Depth & Pareto Findings (Phase 10, `Dev120 + Zh80`)

- **Data-Efficiency Scaling (`Train320` nested subsets, 3 seeds):**
  - `N=80`: Dev120 `0.1278 / 0.7894`, Zh80 `0.0667 / 0.7270` (underfits).
  - `N=160`: Dev120 `0.1695 / 0.8069`, Zh80 `0.1167 / 0.7655`.
  - `N=240`: Dev120 `0.1833 / 0.8098`, Zh80 **`0.2125 / 0.7912`** (`s44 = 0.3000`, `+19/-0`).
  - `N=320`: Dev120 `0.1778 / 0.8207`, Zh80 `0.1750 / 0.7676`.
  Core F1 climbs monotonically through `N=320`, confirming data scaling remains high-leverage for `M15.16.2.6`.
- **Unrolled Training Depth (`train_iters` × 3 seeds):** `train_iters=4` (`0.1778 / 0.8207` Dev, `0.1750 / 0.7676` Zh) beats both `train_iters=2` (`0.1694 / 0.8148`, `0.1583 / 0.7639`) and `train_iters=6` (`0.1694 / 0.8134`, `0.1500 / 0.7608`).
- **Working-Memory Budget Sweep (`token_budget = 32..192`):** Structured RAM stays constant (`191.6–191.8 KB`), `evicted_records_total = 0` at `budget = 128` (`wm_tokens_max = 108`), and EM/F1 stays flat (`0.1917 / 0.8344`) across all budgets.
- **Stop Threshold Pareto (`tau_stop = 0.35..0.99`):** `tau_stop = 0.35` achieves `0.2000 / 0.8326` at `1.708` iters on Dev120 (`0.2500 / 0.7978` on Zh80); frozen `0.55` gives `0.1917 / 0.8344` at `1.875` iters.

---

## 8. Permanent Artifact Preservation (`agent.md` Section 14)

- **Git Branch:** `arena/1da1aa1e-eea` (source scripts, public `data/` splits, reports, `SHA256SUMS`, `artifact_manifest.json`, `RESTORE_INSTRUCTIONS.md`, and core checkpoints).
- **GitHub Release:** `NLA-M15.16.2.5-WorkingMemory-v1.0` (hosts all 23 checkpoints/NPZs, public datasets, `SHA256SUMS`, and `artifact_manifest.json`).
- **Private Gold Protection:** `.private_labels/m15_16_2_5_{sealed_200,blind_160}_gold.jsonl` are excluded via `.gitignore` and omitted from public Git/Release assets.
- **Clean-Directory Recovery:** Verified in `/tmp/verify_m15_16_2_5_release` with `sha256sum -c` and end-to-end pure-NumPy + PyTorch inference checks.
