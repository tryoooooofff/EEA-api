# M15.16.2.7 Recurrent Experiments, Step-Damping Calibration & Frozen Evaluation

## 1. Architecture Comparison (`Arch A`–`E` on `Dev120`, `s44`)

| Architecture | Scope / State Footprint | F1 | EM |
|---|---|---:|---:|
| `Arch_A_full_reencode_short_only` | A_short (<=512 tok; unchunked T>=1024 OOMs on 256MB edge) | 0.5347 | 0.0000 |
| `Arch_B_cached_token_reps` | Full Dev120 (stores [T, 320] FP16 chunk reps) | 0.7837 | 0.1111 |
| `Arch_C_chunked_wm_no_reencode` | Full Dev120 (0 S2-12M re-encodes) | 0.1817 | 0.0000 |
| `Arch_D_selective_reencode_explicit_only` | Full Dev120 (up to 14K) | 0.7742 | 0.1250 |
| `Arch_E_full_recurrent_latent_plus_wm` | Full Dev120 (up to 14K) | 0.8046 | 0.1250 |

## 2. Step-Damping Fix Across `1..32` Iterations (`Dev120`, 3-Seed Mean, `D3`)

| Config | `d=1` F1 / Osc | `d=4` F1 / Osc | `d=8` F1 / Osc | `d=16` F1 / Osc | `d=32` F1 / Osc |
|---|---|---|---|---|---|
| `raw_a0.35_d1.0` | 0.8122 / 0.0000 | 0.7939 / 0.0556 | 0.7386 / 0.2694 | 0.5988 / 0.7000 | 0.3386 / 0.9833 |
| `damped_a0.15_d0.85` | 0.8122 / 0.0000 | 0.8095 / 0.0028 | 0.8060 / 0.0139 | 0.8037 / 0.0306 | 0.8008 / 0.0472 |
| `damped_a0.08_d0.75` | 0.8122 / 0.0000 | 0.8110 / 0.0000 | 0.8115 / 0.0028 | 0.8118 / 0.0028 | 0.8118 / 0.0028 |

## 3. Adaptive `(tau_stop x tau_verify)` Pareto Frontier (`D3`, 3-Seed `Dev120`)

| Config | Mean Iters | Controller (ms) | Oscillation Rate | Mean F1 | Mean EM |
|---|---:|---:|---:|---:|---:|
| `max8_ts0.4_tv0.45` | 1.96 | 13.18 | 0.0056 | 0.8114 | 0.1694 |
| `max8_ts0.55_tv0.45` | 1.96 | 11.75 | 0.0056 | 0.8114 | 0.1694 |
| `max8_ts0.7_tv0.45` | 1.96 | 13.42 | 0.0056 | 0.8114 | 0.1694 |
| `max8_ts0.85_tv0.45` | 1.96 | 12.86 | 0.0056 | 0.8114 | 0.1694 |
| `max16_ts0.55_tv0.45` | 2.55 | 12.42 | 0.0139 | 0.8093 | 0.1667 |
| `max16_ts0.85_tv0.45` | 2.55 | 14.12 | 0.0139 | 0.8093 | 0.1667 |

## 4. Strict 4-Way Frozen Evaluation: Baseline `long_ctrl_latent` vs Chinese-Rebalanced `zh_rebal` (3-Seed Mean ± Std)

| Split | Track | Baseline `latent` EM / F1 | Rebalanced `zh_rebal` EM / F1 |
|---|---|---:|---:|
| `Dev120` | `neural_only` | 0.1111 ± 0.0104 / 0.7837 ± 0.0148 | **0.1667** ± 0.0245 / **0.8080** ± 0.0200 |
| `Dev120` | `det_only` | 0.4250 ± 0.0000 / 0.6375 ± 0.0000 | **0.4250** ± 0.0000 / **0.6375** ± 0.0000 |
| `Dev120` | `hybrid` | 0.2028 ± 0.0104 / 0.7997 ± 0.0172 | **0.2500** ± 0.0312 / **0.8188** ± 0.0219 |
| `Dev120` | `ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT` | 0.1111 ± 0.0104 / 0.7842 ± 0.0145 | **0.1667** ± 0.0245 / **0.8080** ± 0.0200 |
| `Sealed200` | `neural_only` | 0.1450 ± 0.0294 / 0.8029 ± 0.0176 | **0.2383** ± 0.0379 / **0.8380** ± 0.0143 |
| `Sealed200` | `det_only` | 0.4350 ± 0.0000 / 0.6395 ± 0.0000 | **0.4350** ± 0.0000 / **0.6395** ± 0.0000 |
| `Sealed200` | `hybrid` | 0.1483 ± 0.0262 / 0.8126 ± 0.0133 | **0.2583** ± 0.0205 / **0.8465** ± 0.0104 |
| `Sealed200` | `ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT` | 0.1450 ± 0.0294 / 0.8025 ± 0.0172 | **0.2383** ± 0.0379 / **0.8380** ± 0.0143 |
| `Blind160` | `neural_only` | 0.1375 ± 0.0204 / 0.7924 ± 0.0102 | **0.1396** ± 0.0117 / **0.8065** ± 0.0079 |
| `Blind160` | `det_only` | 0.4188 ± 0.0000 / 0.6303 ± 0.0000 | **0.4188** ± 0.0000 / **0.6303** ± 0.0000 |
| `Blind160` | `hybrid` | 0.2021 ± 0.0340 / 0.8020 ± 0.0066 | **0.2292** ± 0.0212 / **0.8118** ± 0.0079 |
| `Blind160` | `ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT` | 0.1375 ± 0.0204 / 0.7929 ± 0.0095 | **0.1396** ± 0.0117 / **0.8065** ± 0.0079 |
