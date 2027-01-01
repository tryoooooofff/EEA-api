# NLA M15.16.2.6 — Calibrated Adaptive Reasoning & Edge Runtime Hardening

**Date:** `2026-12-08` (UTC)  
**Branch:** `arena/1da1aa1e-eea`  
**Compute Policy:** Strict CPU-only (`CUDA_VISIBLE_DEVICES=""`), 1-core primary edge target (`taskset -c 0`), zero external network/API access, zero frozen historical modification.  
**Active Compute Ledger:** **`364.06` substantive active minutes** (`21,843.59s` across `36` verified ledger entries; target `360–420 min` met).  
**Primary Deployable Bundle:** `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_6/checkpoints/m15_16_2_6_edge_int8.npz` (`17.743 MB`, pure NumPy INT8, zero PyTorch, `58.93 MB` total self-contained runtime bundle).

---

## Executive Summary & Key Findings

1. **Resolution of the M15.16.2.5 Verification-Gate Paradox (`Cand D` vs `Cand E_v2`):**
   - Across a 13-threshold sweep (`tau_verify ∈ [0.00, 1.00]`) at both `T_verify=5.0` and `T_verify=1.0`, `Cand E_v2` exhibits identical `Dev120` 3-seed metrics from `tau=0.00` to `0.60` (`0.1778 EM / 0.8207 F1`, `+3.00 / -0.67`, step precision `0.596`, step recall `0.946`, step `FAR=0.558`).
   - Thus, **`tau_verify=0.45` was NOT suppressing valid edits**; rather, `verify_head` in `Cand E_v2` was **over-accepting** harmful proposals (`FAR=0.558`) because `Cand E_v2` training generated predominantly positive `verify_y=1` targets.
   - Training **matched 3-seed `Cand D_v2` (`use_verify=False`, `use_raw_seq_bridge=False`)** resolves the single-seed `Cand D` (`s43`) comparison from M15.16.2.5: on matched `Stage-1 s43`, `Cand E_v2` (`0.1778 / 0.8207` Dev120, `0.1750 / 0.7676` Zh80) outperforms `Cand D_v2` (`0.1750 / 0.8104` Dev120, `0.1583 / 0.7591` Zh80), whereas across the **uncalibrated full 3×3 Stage-1 × Controller matrix**, `Cand D_v2` had lower off-diagonal regressions (`0.44` vs `1.11`/cell; `0.1630` vs `0.1556` EM) until deterministic evidence checks and `Train520` retraining were applied.
2. **Evidence-Aware Gate & Calibration (`Dev120`, `Zh80`, `Sealed200_v2`, `Blind160_v2`):**
   - On M15.16.2.5's `3×3` matrix, **Deterministic Evidence Checking (`det_evidence`)** improved `Dev120` 9-cell F1 to `0.8189 (+0.0229, p=0.000)`, boosted `Zh80` F1 to `0.7790`, and reduced regressions (`1.11 -> 0.89`).
   - On M15.16.2.6's new `Stage1_v2 + Cand E_v3` (`Train520`), **`det_evidence` cut regressions by 50–60%** (`Sealed200_v2`: `3.22 -> 1.33`; `Blind160_v2`: `6.78 -> 3.44`) while preserving high EM/F1 (`0.3817 / 0.8866` Sealed200_v2; `0.3111 / 0.8590` Blind160_v2) and lifting **256 MB pure-NumPy INT8** `Zh80` 9-cell EM from `0.1625` to **`0.2028`** (`Dev120` `0.3342 / 0.9193`, `s45×s45` `0.4250 / 0.9302`).
3. **Challenge v2 Independent Multilingual Benchmark (`+660` New Examples, Zero Overlap):**
   - Built `Train+200 / Dev+100 / Sealed200_v2 / Blind160_v2` with **0 text, 0 entity, and 0 frame-signature overlap** across all splits and vs all M15.16.2.5 splits; 25% annotation audit (`165/660`) passed `0` char/token/span errors.
   - Retraining `Stage-1 v2` + `Cand E_v3` on `Train520` (`320 + 200`, strict 0-overlap 4-fold grouped OOF) leaped on one-time frozen evaluation:
     - **`Sealed200_v2` (3×3 mean):** `Stage1_v1` `0.0667/0.6802` → `Stage1_v2` `0.3467/0.8830` → **`Cand E_v3 (tau=0.45)` `0.3967 EM / 0.8877 F1`** (`+5.00 pp` EM over `Stage1_v2`; `Cand D_v3` regressed to `0.3400/0.8523` with `9.89` regressions/cell).
     - **`Blind160_v2` (3×3 mean):** `Stage1_v1` `0.0646/0.6452` → `Stage1_v2` `0.2917/0.8444` → **`Cand E_v3 (tau=0.45)` `0.3160 EM / 0.8617 F1`** (`+2.43 pp` EM, `+0.0173` F1 over `Stage1_v2`; `Cand D_v3` dropped to `0.2715/0.8093` with `9.11` regressions/cell).
4. **Pure-NumPy INT8 Edge Runtime & Hardening (`Zero PyTorch`, `256 MB prlimit`, `25k+10k` Soak):**
   - Full `3×3` INT8 vs PyTorch FP32 parity: `Dev120` `0.3130` vs `0.3148` (`99.0%` example agreement), `Dev_v2_100` `0.3267` vs `0.3311` (`99.3%` agreement), `Zh80` `0.1625` vs `0.1611`.
   - Under `taskset -c 0 prlimit --as=256M --data=256M`: **`torch_loaded=False`**, `VmHWM=105.15–105.51 MB`, `VmSize=207.94 MB`, cold load `197 ms`, `39.2–40.2 ms/ex` (`p99=53.6 ms`).
   - **25,000-call 1-core offline soak (`neural_threshold`)**: `1,585.17s` (`15.77 ex/s`, `p50=62.35 ms`, `p99=81.63 ms`), `VmHWM=115.43 MB`, RSS drift **`0.77 MB`**. **10,000-call `det_evidence` soak**: `593.59s` (`16.85 ex/s`, `p99=75.73 ms`), RSS drift **`0.26 MB`**.
5. **`0.1B` Edge Feasibility Verdict:**
   - A 100M-class (`12L d=768`, `100.4M` params) backbone **cannot** pass `256 MB` `prlimit` in any precision (`FP32`, `INT8`, `INT4` all fail allocation under `256 MB` virtual AS), and `FP32` fails `512 MB` (`383 MB` weights + workspace).
   - **Streaming INT8 (`98.6 MB` disk, `VmHWM=204.6–240.4 MB`) and INT4 (`53.6 MB` disk, `VmHWM=183.6 MB`) pass `384 MB` and `512 MB` `prlimit`**, with finite activations (`out_norm=270.99` at `T=96`), at **`390.6 ms/ex` (INT8) / `443.2 ms/ex` (INT4)** on 1 CPU core (`~9.8×` slower than our `39.97 ms` 12M INT8 runtime).

---

## Phase 0 — Baseline Reproduction & Statistical Audit

- **Protected historical manifests verified intact:** `m15_16_2_3` (`31/31`), `m15_16_2_4` (`37/37`), `m15_16_2_5` (`66/66`) `SHA256SUMS` passed with `0` failures.
- **Pure-NumPy INT8 baseline reproduced (`cand_E_v2_edge_int8.npz`, `256 MB prlimit`, 1 core):** `Dev120 = 0.1917 EM / 0.8350 F1` (`40.66 ms/ex`), `Zh80 = 0.2500 EM / 0.7968 F1` (`38.51 ms/ex`), `VmHWM = 107.05 MB`.
- **Statistical unit audit of M15.16.2.5 Phase 8 (`p=0.003` / `p=0.010`):** Phase 8 paired Stage-1 3-seed mean (`s43..45`) against `Cand E_v2` 3-seed mean initialized only from `Stage-1 s43`. Direct pairing against `Stage-1 s43` yields `Sealed200 +2.00 pp (p=0.080)` EM / `+0.0165 (p=0.009)` F1, and `Blind160 +2.08 pp (p=0.007)` EM / `+0.0231 (p=0.002)` F1. M15.16.2.6 therefore adopts **full 9-cell (3×3) Stage-1 × Controller paired evaluation** as its primary robustness standard.

---

## Phase 1 — Verification-Gate Calibration & Matched `Cand D_v2` vs `E_v2`

| Policy / Threshold (`Dev120` 3-seed, `Stage-1 s43`) | EM | Core F1 | +Fix / -Reg | Net Gain | Step Prec | Step Rec | Step FAR | Step FRR | Iters | Ret/Ex |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `E_v2` `tau=0.00..0.60` (`T=5.0`) | `0.1778` | `0.8207` | `+3.00 / -0.67` | `+2.33` | `0.596` | `0.946` | `0.558` | `0.054` | `1.89` | `1.03` |
| `E_v2` `tau=0.70` (`T=5.0`) | `0.1667` | `0.8107` | `+1.33 / -0.33` | `+1.00` | `0.656` | `0.461` | — | — | `1.97` | — |
| `E_v2` `tau=0.80` (`T=5.0`) | `0.1583` | `0.7923` | `+0.00 / -0.00` | `0.00` | `0.111` | `0.006` | — | — | `2.13` | — |
| `E_v2` `tau=1.00` (`T=5.0` & `T=1.0`) | `0.1583` | `0.7917` | `+0.00 / -0.00` | `0.00` | `0.000` | `0.000` | `0.000` | `1.000` | `2.14` | `1.43` |
| `4_isotonic_cal_tau0.40` | `0.1778` | **`0.8215`** | `+2.67 / -0.33` | `+2.33` | — | — | — | — | — | — |
| `5a_det_evidence_only` (`Zh80`: `0.1667 / 0.7773`) | `0.1778` | `0.8197` | `+3.00 / -0.67` | `+2.33` | — | — | — | — | — | — |
| `5b_hybrid_evidence_tau0.30_T5` (`Zh80`: `0.1750 / 0.7697`) | `0.1778` | `0.8208` | `+3.00 / -0.67` | `+2.33` | — | — | — | — | — | — |
| **`ref_cand_D_v2_noverify` (matched 3-seed)** | `0.1750` | `0.8104` | `+2.00 / -0.00` | `+2.00` | — | — | — | — | — | — |

On `ZhChallenge80` (`s43` 3-seed), `Cand E_v2` (`0.1750 EM / 0.7676 F1`, `+9.00/-0.00`) clearly beats matched `Cand D_v2` (`0.1583 EM / 0.7591 F1`, `+8.00/-0.33`), and `det_evidence` lifts `Zh80` F1 to `0.7773`.

---

## Phase 2 — Full `3×3` Cross-Seed Robustness Matrix (`9` Cells)

Stage-1 `Dev120` anchors: `s43=0.1583/0.7917`, `s44=0.1417/0.8237`, `s45=0.1167/0.7725` (mean `0.1389/0.7960`).

| Policy (`3×3` on `Stage1_v1 s43..45`) | Dev 9-Cell EM | ΔEM vs Own S1 (`p`) | Dev 9-Cell F1 | ΔF1 vs Own S1 (`p`) | Diag / Offdiag EM | Mean Reg/Cell | Zh80 9-Cell EM / F1 |
|---|---:|---:|---:|---:|---|---:|---:|
| `E_v2_fixed_0.45_T5` | `0.1556 ± 0.0261` | `+0.0167` (`0.022`) | `0.8177` | `+0.0217` (`0.001`) | `0.1639` / `0.1514` | `1.11` | `0.1403 / 0.7748` |
| `E_v2_isotonic_0.40` | `0.1509 ± 0.0268` | `+0.0120` (`0.066`) | `0.8158` | `+0.0198` (`0.001`) | `0.1583` / `0.1472` | `1.00` | `0.1389 / 0.7740` |
| `E_v2_det_evidence` | `0.1537 ± 0.0252` | `+0.0148` (`0.031`) | **`0.8189`** | **`+0.0229`** (`0.000`) | `0.1556` / `0.1528` | `0.89` | `0.1347 / 0.7790` |
| `E_v2_hybrid_evidence_0.35` | `0.1546 ± 0.0270` | `+0.0157` (`0.028`) | `0.8180` | `+0.0220` (`0.000`) | `0.1611` / `0.1514` | `1.11` | `0.1403 / 0.7755` |
| `D_v2_noverify_matched` | **`0.1630 ± 0.0180`** | **`+0.0241`** (`0.000`) | `0.8119` | `+0.0159` (`0.014`) | `0.1694` / `0.1597` | **`0.44`** | `0.1264 / 0.7727` |

**Insight:** Across mismatched `Stage-1` seeds, `E_v2` suffered `1.11` regressions/cell because its proposal head was under-regularized against clean-slot drift while its `verify_head` over-accepted (`FAR=0.558`). `Cand D_v2` regularized proposals directly (`0.44` regressions/cell), at the cost of lower F1 (`0.8119` vs `0.8189`) and lower `Zh80` accuracy (`0.1264`).

---

## Phase 3 — OOF Provenance, Error Taxonomy & Risk-Sensitive Training

- **OOF Provenance (`4 × 320 = 1,280` pool):** `combined_strict_grouped_4x4` achieved **0 exact-index, 0 entity, 0 scenario-family, 0 predicate, and 0 construction overlap** (`oof_frame_em=0.025`). Pool diversity: `406` clean initial, `746` erroneous needing repair, `108` missing-info/unrecoverable, `20` ambiguous.
- **Rare Error Taxonomy (`4×320 OOF` vs `Dev120`):** `multi_token_boundary_error` (`525` / `77`), `wrong_predicate_error` (`356` / `46`), `numeric_semantic_role_error` (`242` / `35`), `source_destination_reversal` (`131` / `1`), `coreference_error` (`129` / `13`), `missing_role_error` (`87` / `6`), `false_ambiguity_or_status` (`83` / `2`), `incorrect_condition_attachment` (`62` / `8`).
- **Risk-Sensitive 3×3 Results (`Stage1_v1`):**
  - `R1_hybrid_tau0.35`: `Dev120 = 0.1518 / 0.8203` (`+0.0129`, reg `0.89`, `FAR=0.5853`), `Zh80 = 0.0931 / 0.7787`.
  - `R2/R3_T1_tau0.45`: `Dev120 = 0.1435 / 0.8175`, `Zh80 = 0.1139 / 0.7741`. Note: `R2` and `R3` converged identically because `R3`'s `role_safe` target reduced to `R2`'s binary predicate on the OOF batches; furthermore, adding heavy retention penalties on the small `320` pool slightly over-conservative-shifted `Zh80` EM compared to scaling data diversity (`Train520`).

---

## Phase 4 — Data Composition (`N=80..320`), Controlled `N=240` Sampling & Chinese Diagnosis

- **Why `N=240` peaked in M15.16.2.5 (`phase4_composition_and_zh_diagnosis.json`):** `train_N80` and `train_N160` were **100% English (`0.0%` ZH/Mixed)**. `train_N240_prefix` was `32.92%` ZH (`0` mixed, `0` omitted-arg), while the tail (`240→320`) was **`65.0%` ZH+Mixed** including all `mixed_zh_en`, `multi_token_compound`, and `underspecified_omitted`.
- **Controlled `N=240` Sampling (`3-seed` on `Stage-1 s43`):**
  - `S1_prefix_240`: `Dev120 = 0.1528 / 0.8051` (`-0.56 pp` net), `Zh80 = 0.1417 / 0.7557`.
  - `S2_stratified_bilingual_240`: `Dev120 = 0.1611 / 0.8082`, `Zh80 = 0.1667 / 0.7893`.
  - **`S3_balanced_error_rare_240`**: **`Dev120 = 0.1833 / 0.8041` (`+2.50 pp`, beats `FULL_320 = 0.1778`)**, `Zh80 = 0.1625`.
  - `S4_max_zh_exposure_240`: `Dev120 = 0.1639 / 0.8045`, `Zh80 = 0.1333 / 0.7757`.
- **Root Cause of Chinese Accuracy Gap:**
  1. **Tokenizer byte-fallback OOV:** `zh` byte-fallback rate is **`7.19%` on `Dev120`** (`4.84%` on pure ZH constructions in `ZhChallenge80`) vs **`0.0%` on `en` and `mixed`**.
  2. **Chinese subword/span boundary mismatch:** On `Dev120`, `zh` `theme` F1 is `0.9061` yet `theme` EM is only **`0.2308`** (vs `en` `theme` EM **`0.9041`**); `zh` `predicate` EM is `0.3590` (vs `en` `0.5753`). On `Zh80`, `zh_omitted_arg` `status_acc` was `0.30` and `zh_bei` `predicate` EM was `0.00`.

---

## Phase 5 — Independent Multilingual Challenge v2 & One-Time Frozen Evaluation

- **Benchmark Construction (`660` examples):** `v2_train=200`, `v2_dev=100`, `v2_sealed=200`, `v2_blind=160` (`47.5% EN / 47.5% ZH / 5% Mixed` per split; **0 text, 0 entity, 0 frame-signature overlap** across all 10 split-pair checks; `165/660 = 25%` annotation audit passed with `0` errors).
- **Dev Selection (`3×3`, `Dev120 / Zh80 / Dev_v2_100`):** `Cand E_v3 (Train520)` achieved `0.3148 / 0.1611 / 0.3311` (`tau=0.45`) and `0.3343 / 0.2000 / 0.3122` (`det_evidence`).
- **One-Time Frozen Challenge v2 Evaluation (`3×3` means across all 9 Stage-1 × Controller pairs):**

| System (`3×3` Mean) | Sealed200_v2 EM / F1 | Sealed Reg / Cor | Sealed EN / Mix / ZH EM | Blind160_v2 EM / F1 | Blind Reg / Cor | Blind EN / Mix / ZH EM |
|---|---:|---|---:|---:|---|---:|
| `Stage1_v1 (M15.16.2.5)` | `0.0667 / 0.6802` | — | `0.109 / 0.033 / 0.028` | `0.0646 / 0.6452` | — | `0.105 / 0.042 / 0.026` |
| `Stage1_v2 (Train520)` | `0.3467 / 0.8830` | — | `0.530 / 0.433 / 0.154` | `0.2917 / 0.8444` | — | `0.526 / 0.375 / 0.048` |
| `Cand E_v2 (M15.16.2.5)` | `0.0783 / 0.7079` | `1.56 / 3.89` | `0.133 / 0.033 / 0.028` | `0.0715 / 0.6576` | `0.78 / 1.89` | `0.107 / 0.056 / 0.038` |
| `Cand D_v2 (on S1_v1)` | `0.0833 / 0.7142` | `0.78 / 4.11` | `0.132 / 0.044 / 0.039` | `0.0688 / 0.6631` | `1.11 / 1.78` | `0.113 / 0.042 / 0.028` |
| `Cand D_v3 (on S1_v2)` | `0.3400 / 0.8523` | `9.89 / 8.56` | `0.537 / 0.467 / 0.130` | `0.2715 / 0.8093` | `9.11 / 5.89` | `0.485 / 0.417 / 0.042` |
| **`Cand E_v3 (tau=0.45)`** | **`0.3967 / 0.8877`** | `3.22 / 13.22` | `0.581 / 0.478 / 0.204` | **`0.3160 / 0.8617`** | `6.78 / 10.67` | `0.509 / 0.444 / 0.110` |
| `Cand E_v3 (hybrid 0.35)` | `0.3956 / 0.8872` | `3.11 / 12.89` | `0.580 / 0.489 / 0.201` | `0.3153 / 0.8598` | `6.78 / 10.56` | `0.509 / 0.431 / 0.110` |
| **`Cand E_v3 (det_ev)`** | `0.3817 / 0.8866` | **`1.33`** / `8.33` | `0.557 / 0.444 / 0.200` | `0.3111 / 0.8590` | **`3.44`** / `6.56` | **`0.525`** / `0.403 / 0.088` |

**Result:** With diverse `Train520` OOF, **calibrated/verified `Cand E_v3` beats `Cand D_v3` (`use_verify=False`) decisively** (`+5.67 pp` on `Sealed200_v2`, `+4.45 pp` on `Blind160_v2`, `3×` fewer regressions), and `det_ev` halves regressions again (`1.33` / `3.44`).

---

## Phases 6 & 7 — Pure-NumPy INT8 Parity & 1-Core Edge Hardening

- **Full `3×3` Pure-NumPy INT8 vs PyTorch FP32 Parity (`Phase 6`):**
  - `neural_threshold` (`Dev120 / Zh80 / Dev_v2_100`): PyTorch `0.3148 / 0.1611 / 0.3311` vs NumPy INT8 `0.3130 / 0.1625 / 0.3267` (`99.0% / 98.1% / 99.3%` per-example EM agreement; mean F1 diff `≤ 0.001`).
  - Intermediate step parity (`s45×s45`): FP16 `step_verify_prob0` max diff `0.0021`, `step_stop_prob` `0.00049`; INT8 `step_verify_prob0` mean diff `0.00573`, `step_stop_prob` `0.00651`.
- **Full `3×3` Pure-NumPy INT8 `det_evidence` & `hybrid_evidence` under `256 MB prlimit` (`Phase 7B`, `54/54` runs passed):**
  - `det_evidence` 9-cell INT8: `Dev120 = 0.3342 / 0.9193`, **`Zh80 = 0.2028 / 0.8269`**, `Dev_v2_100 = 0.3144 / 0.8881`, `max VmHWM = 105.49 MB`, `torch_loaded = False`.
  - `hybrid_evidence` 9-cell INT8: `Dev120 = 0.3111 / 0.9128`, `Zh80 = 0.1681 / 0.8188`, `Dev_v2_100 = 0.3311 / 0.8981`, `max VmHWM = 105.51 MB`, `torch_loaded = False`.
- **OS `prlimit` & Offline Hardening (`Phase 7`):**
  - Passes **`256 MB`**, **`384 MB`**, and **`512 MB`** `--as` / `--data` `prlimit` on 1 CPU core (`VmHWM = 105.15 MB`, `VmSize = 207.94 MB`, cold load `196.96 ms`, `39.97 ms/ex`, `p99 = 53.59 ms`).
  - **25,000 sequential 1-core calls (`neural_threshold`, `socket.socket` blocked):** `1,585.17s` (`15.77 ex/s`, `p50=62.35 ms`, `p95=73.23 ms`, `p99=81.63 ms`), `VmHWM=115.43 MB`, post-warmup RSS drift **`0.77 MB`**.
  - **10,000 sequential 1-core calls (`det_evidence`, `socket.socket` blocked):** `593.59s` (`16.85 ex/s`, `p50=58.73 ms`, `p99=75.73 ms`), post-warmup RSS drift **`0.26 MB`** (note: parent process in `P7B` had imported `torch` earlier during NPZ export, baseline `773.77 MB`; clean torch-free `det_evidence` memory verified in all 27 `256 MB` subprocesses at `VmHWM ≤ 105.49 MB`).
  - **Adversarial & Offline Guards:** Empty, whitespace, single ASCII/CJK, pure punctuation, UTF-8 emoji, duplicate entity, and `>256` token truncation all passed with `0` NaN/Inf.
  - **Self-contained INT8 storage footprint:** `17.743 MB` INT8 NPZ + `0.452 MB` tokenizer + `0.039 MB` runtime scripts + `40.7 MB` NumPy wheel dir = **`58.93 MB`** (`<6%` of `1 GB` limit).

---

## Phase 8 — `0.1B` Edge Feasibility Verdict

Evaluated `dense_12L_d768` (`94.4M` backbone / `100.4M` total) and `deep_20L_d576` (`98.1M` / `104.1M` total) on 1 CPU core:
- **Storage:** `FP32 383 MB`, `FP16 191.5 MB`, `INT8 98.6 MB`, `INT4 53.6 MB` — all fit under `1 GB` disk.
- **`prlimit` Matrix:** `FP32` fails `256 / 384 / 512 MB`; `INT8 cached FP32` passes `512 MB` only (`VmHWM=435 MB`); **`INT8 streaming` (`VmHWM=204.6 MB`) and `INT4 streaming` (`VmHWM=183.6 MB`) pass `384 MB` and `512 MB`, and fail `256 MB`** (note: `P8` random `s` scaling overflowed `out_norm`; `P7B` verified finite Xavier-scaled INT8 streaming `out_norm=221.3 / 271.0 / 312.9` at `VmHWM=232.4–240.4 MB` under `512 MB`).
- **1-Core Latency (`T=96`):** `FP32 240.7 ms`, `FP16 streaming 370.6 ms`, **`INT8 streaming 390.6 ms` (`+15–25 ms` controller)**, `INT4 streaming 443.2 ms` — **`~9.8×` slower** than the 12M INT8 runtime (`39.97 ms`).
- **KV Cache vs Working Memory (`T=512`):** Raw FP16 KV cache (`18.0 MB`, `144 MB` FP32 at `T=2048`) vs compressed `128-tok` working memory (`0.406 MB` = `97.7–99.4%` reduction).
- **Verdict:** A `0.1B` INT8-streaming model IS feasible on `512 MB` / `384 MB` edge nodes at `~0.41s/ex` (`T=96`), NOT on `256 MB` hard-capped devices, and requires SIMD INT8/INT4 kernels before approaching real-time multi-turn throughput.

---

## Artifact & Reproducibility Summary

- **Git-tracked core checkpoints (`~80.1 MB`):** `stage1_v2_520_s43..45.pt`, `cand_D_v3_520_s43..45.pt`, `cand_E_v3_520_s43..45.pt`, `m15_16_2_6_edge_int8.npz`.
- **Gitignored reproducible secondary checkpoints (`checkpoints/`):** `cand_D_v2_noverify_s43..45.pt`, `risk_R1..R3_s43..45.pt`, `n240_S1..S4_*.pt`, `m15_16_2_6_edge_fp16.npz` (all deterministically reproducible from the committed Phase 1/3/4/6 scripts; `.private_labels/` & `.oof_caches/` also remain gitignored per leakage policy).
- **Checksums & Manifest:** `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_6/SHA256SUMS` and `artifact_manifest.json` verify every tracked script, dataset, core checkpoint, and report.
