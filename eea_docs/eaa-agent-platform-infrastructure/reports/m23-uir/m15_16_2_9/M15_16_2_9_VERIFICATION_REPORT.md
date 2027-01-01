# NLA M15.16.2.9 — Verification & Error Recovery Report

## 1. Natural Model Error Audit (`Neural_Only` vs `Hybrid_Verified`)

| Model | Split | `n` | `Neural_Only` EM | `Hybrid_Verified` EM | Natural Errors | Detected | Recovered | Clean FRR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CandC_s44` | `mg_dev120` | 120 | 0.3667 | 0.3917 | 76 | 43/76 (0.57) | 3 | 0.0000 |
| `CandD_s43` | `mg_dev120` | 120 | 0.4167 | 0.4583 | 70 | 44/70 (0.63) | 5 | 0.0000 |
| `CandE_s43` | `mg_dev120` | 120 | 0.9667 | 0.9667 | 4 | 0/4 (0.00) | 0 | 0.0000 |
| `CandF_s43` | `mg_dev120` | 120 | 1.0000 | 1.0000 | 0 | 0/0 | 0 | 0.0000 |
| `CandF_s43` | `m16_2_dev60` | 60 | 0.4000 | 0.4333 | 36 | 9/36 (0.25) | 2 | 0.0000 |

## 2. Controlled Injected Corruption Suite (`150` Corruptions + `120` Clean)

- **Clean Gold FRR (`n=120`):** `0.0000`
- **Overall Injected Detection Recall (`150/150`):** **`1.0000`**

| Corruption Type | `n` | Detected | Recall |
| --- | ---: | ---: | ---: |
| `role_leak_id` | 30 | 30 | 1.0000 |
| `div_by_zero` | 30 | 30 | 1.0000 |
| `negative_inventory_reversal` | 30 | 30 | 1.0000 |
| `dangling_res_ref` | 30 | 30 | 1.0000 |
| `arity_mismatch` | 30 | 30 | 1.0000 |
