# NLA M15.16.2.10 — Symbolic Verification & Error Recovery Report

## 1. Natural Model Errors (Audit-Only vs Hybrid-Verified)

| Model | Split | `n` | `Neural_Only` EM | `Hybrid_Verified` EM | Nat. Errors | Detected | Error Det. Rate | Recovered | Clean False-Flag Rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CandC_s44` | `cm_dev60` | 60 | 0.7667 | **0.7667** | 14 | 1 | 0.0714 | 0 | 0.0000 |
| `CandD_s44` | `cm_dev60` | 60 | 0.8167 | **0.8167** | 11 | 2 | 0.1818 | 0 | 0.0000 |
| `CandE_s44` | `mg_dev120` | 120 | 0.9417 | **0.9417** | 7 | 6 | 0.8571 | 0 | 0.0708 |
| `CandE_s44` | `cm_dev60` | 60 | 0.8167 | **0.8167** | 11 | 1 | 0.0909 | 0 | 0.0000 |
| `CandE_s44` | `m16_dev60` | 60 | 0.1500 | **0.1500** | 51 | 32 | 0.6275 | 1 | 0.2222 |

## 2. Controlled Injected Compositional Error Modes

| Corruption Mode | `n` | Detected | Detection Rate | Repaired Exact EM | Repaired `CLARIFY` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `role_leak` | 17 | 17 | **1.0000** | 17 | 0 |
| `dangling_res` | 149 | 149 | **1.0000** | 0 | 0 |
| `forward_res_cycle` | 149 | 149 | **1.0000** | 0 | 0 |
| `div_zero_const` | 149 | 149 | **1.0000** | 0 | 149 |
| `unused_operand_drop` | 69 | 69 | **1.0000** | 0 | 0 |
