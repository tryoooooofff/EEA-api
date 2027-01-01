# NLA M15.16.2.11 Phase 7 — Frozen Statistical Validation & One-Shot Sealed/Blind Evaluation

- **Freeze Timestamp**: `2026-12-10T08:59:35Z`
- **INT8 Edge Export (`CandE_s45`, `15.44 MB`, 1-core `256MB prlimit`)**: `MathGen_Sealed160 = 0.5000` (`80/160`), `VmHWM_MB = 98.66 MB`, `mean_ms = 27.29 ms`, `torch_in_sys_modules = False`

## MathGen_Dev100

| Track / System | Mean (or 3-Seed Mean±Std) | 95% CI / Best Seed | Depth `1 / 2 / 3 / 4 / 5 / 6` | McNemar `p` vs M10 |
| --- | ---: | ---: | --- | ---: |
| Deterministic-Only (`0` params) | 0.0000 | [0.0000, 0.0000] | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | - |
| `CandA` (M10 `CandE_s44`, Neural-Only) | 0.2100 | [0.1300, 0.2900] | 0.2391 / 0.3333 / 0.0 / 0.3333 / 0.0 / 0.0 | ref |
| `Track1_CandE_GoalDAG_3Seed` | **0.7000±0.0327** | best `0.7400` [0.6500, 0.8300] | 0.8913 / 0.9583 / 0.8333 / 0.0 / 0.0 / 0.0 | `0.0` |
| `Track1_CandF_RecurrentAWM_3Seed` | **0.6867±0.0236** | best `0.7200` [0.6300, 0.8000] | 0.8478 / 0.9583 / 0.8333 / 0.0 / 0.0 / 0.0 | `0.0` |
| `Track4_CandG_HybridVerifier_3Seed` | **0.7033±0.0189** | best `0.7300` [0.6500, 0.8100] | 0.8696 / 0.9583 / 0.8333 / 0.0 / 0.0 / 0.0 | `0.0` |
| `CandF_ObjF_D4Bridge_s44` (Neural-Only) | 0.6400 | [0.5500, 0.7400] | 0.8261 / 0.75 / 0.5 / 0.1667 / 0.1667 / 0.0 | `0.0` |
| `CandE_ObjD + OOFRecovery` (Hybrid) | 0.6600 | [0.5600, 0.7500] | 0.8478 / 0.7917 / 0.6667 / 0.0 / 0.0 / 0.0 | - |
| `Oracle` (`ORACLE DIAGNOSTIC`) | 0.7400 | [0.6500, 0.8300] | 0.8913 / 0.9583 / 0.8333 / 0.0 / 0.0 / 0.0 | - |

## MathGen_Sealed160

| Track / System | Mean (or 3-Seed Mean±Std) | 95% CI / Best Seed | Depth `1 / 2 / 3 / 4 / 5 / 6` | McNemar `p` vs M10 |
| --- | ---: | ---: | --- | ---: |
| Deterministic-Only (`0` params) | 0.0000 | [0.0000, 0.0000] | 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | - |
| `CandA` (M10 `CandE_s44`, Neural-Only) | 0.1750 | [0.1187, 0.2375] | 0.1857 / 0.35 / 0.0 / 0.0 / 0.1 / 0.0 | ref |
| `Track1_CandE_GoalDAG_3Seed` | **0.5250±0.0234** | best `0.5563` [0.4813, 0.6312] | 0.7857 / 0.65 / 0.4 / 0.0 / 0.0 / 0.0 | `0.0` |
| `Track1_CandF_RecurrentAWM_3Seed` | **0.5209±0.0474** | best `0.5875` [0.5062, 0.6625] | 0.8 / 0.725 / 0.45 / 0.0 / 0.0 / 0.0 | `0.0` |
| `Track4_CandG_HybridVerifier_3Seed` | **0.5104±0.0511** | best `0.5813` [0.5000, 0.6562] | 0.7857 / 0.725 / 0.45 / 0.0 / 0.0 / 0.0 | `0.0` |
| `CandF_ObjF_D4Bridge_s44` (Neural-Only) | 0.5250 | [0.4437, 0.6000] | 0.6714 / 0.65 / 0.35 / 0.4 / 0.0 / 0.0 | `0.0` |
| `CandE_ObjD + OOFRecovery` (Hybrid) | 0.5250 | [0.4437, 0.6000] | 0.7571 / 0.575 / 0.4 / 0.0 / 0.0 / 0.0 | - |
| `Oracle` (`ORACLE DIAGNOSTIC`) | 0.5000 | [0.4188, 0.5813] | 0.6857 / 0.6 / 0.4 / 0.0 / 0.0 / 0.0 | - |

## MathGen_BlindOOD160

| Track / System | Mean (or 3-Seed Mean±Std) | 95% CI / Best Seed | Depth `1 / 2 / 3 / 4 / 5 / 6` | McNemar `p` vs M10 |
| --- | ---: | ---: | --- | ---: |
| Deterministic-Only (`0` params) | 0.0000 | [0.0000, 0.0000] | - / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | - |
| `CandA` (M10 `CandE_s44`, Neural-Only) | 0.0500 | [0.0187, 0.0875] | - / 0.1296 / 0.0 / 0.0278 / 0.0 / 0.0 | ref |
| `Track1_CandE_GoalDAG_3Seed` | **0.0021±0.0030** | best `0.0063` [0.0000, 0.0187] | - / 0.0185 / 0.0 / 0.0 / 0.0 / 0.0 | `0.0390625` |
| `Track1_CandF_RecurrentAWM_3Seed` | **0.0062±0.0088** | best `0.0187` [0.0000, 0.0375] | - / 0.0556 / 0.0 / 0.0 / 0.0 / 0.0 | `0.2265625` |
| `Track4_CandG_HybridVerifier_3Seed` | **0.0062±0.0088** | best `0.0187` [0.0000, 0.0375] | - / 0.0556 / 0.0 / 0.0 / 0.0 / 0.0 | `0.2265625` |
| `CandF_ObjF_D4Bridge_s44` (Neural-Only) | 0.0187 | [0.0000, 0.0437] | - / 0.0 / 0.0 / 0.0833 / 0.0 / 0.0 | `0.1796875` |
| `CandE_ObjD + OOFRecovery` (Hybrid) | 0.0000 | [0.0000, 0.0000] | - / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | - |
| `Oracle` (`ORACLE DIAGNOSTIC`) | 0.0000 | [0.0000, 0.0000] | - / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 | - |

