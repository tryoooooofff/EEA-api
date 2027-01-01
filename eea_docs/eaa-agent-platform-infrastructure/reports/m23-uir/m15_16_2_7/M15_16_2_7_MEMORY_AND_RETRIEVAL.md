# M15.16.2.7 Evidence Memory, Retrieval Strategies & Adversarial Needle Stress

## 1. Seven Evidence Retrieval Strategies (`Dev120`, 3-Seed Mean ± Std)

| Strategy | Recall@3 | Precision@3 | Cross-Chunk Retention | F1 (Mean ± Std) | EM (Mean ± Std) |
|---|---:|---:|---:|---:|---:|
| `1_recency` | 0.5840 | 0.5111 | 0.6396 | 0.7711 ± 0.0139 | 0.1111 ± 0.0157 |
| `2_entity` | 0.9833 | 0.8417 | 1.0000 | 0.7837 ± 0.0148 | 0.1111 ± 0.0104 |
| `3_relation` | 0.9167 | 0.7889 | 0.9361 | 0.7539 ± 0.0114 | 0.1056 ± 0.0157 |
| `4_goal` | 0.9625 | 0.8278 | 0.9833 | 0.7809 ± 0.0168 | 0.1084 ± 0.0236 |
| `5_learned` | 0.9833 | 0.8417 | 1.0000 | 0.7837 ± 0.0148 | 0.1111 ± 0.0104 |
| `6_det_index` | 0.9625 | 0.8278 | 0.9833 | 0.7809 ± 0.0168 | 0.1084 ± 0.0236 |
| `7_hybrid` | 0.9833 | 0.8417 | 1.0000 | 0.7837 ± 0.0148 | 0.1111 ± 0.0104 |

## 2. Adversarial `16K` Needle-Position & `[DEV-XXXX-ALT]` Near-Miss Collision Stress (`n=24` x 4, `D2`)

| Condition | Mean Chunks | `1_recency` R@3 / F1 | `5_learned` R@3 / F1 | `7_hybrid` R@3 / F1 |
|---|---:|---:|---:|---:|
| `needle_early_16k` | 36.1 | 0.0000 / 0.0208 | 1.0000 / 0.8338 | 1.0000 / 0.8338 |
| `needle_middle_16k` | 35.9 | 0.0000 / 0.0208 | 1.0000 / 0.8338 | 1.0000 / 0.8338 |
| `needle_late_16k` | 36.1 | 1.0000 / 0.8338 | 1.0000 / 0.8338 | 1.0000 / 0.8338 |
| `near_miss_op_middle_16k` | 33.0 | 0.0000 / 0.0208 | 0.9792 / 0.8325 | 0.9792 / 0.8325 |

## 3. Bounded Working Memory Budgets (`128`, `256`, `512` Token-Equivalent) & Five Memory Ablations (`Dev120`, 3-Seed)

| Budget / Ablation | Mean State/WM (B) | Evidence (B) | Retention | Mean F1 | Mean EM |
|---|---:|---:|---:|---:|---:|
| `budget_128` | 1318.7 | — | 1.0000 | 0.7837 | 0.1111 |
| `budget_256` | 2138.1 | — | 1.0000 | 0.7837 | 0.1111 |
| `budget_512` | 2475.3 | — | 1.0000 | 0.7837 | 0.1111 |
| `1_no_persistent_wm` | 64.0 | 22326.4 | 0.8972 | 0.7732 | 0.1167 |
| `2_unbounded_full_history` | 4403469.7 | 22326.4 | 1.0000 | 0.7837 | 0.1111 |
| `3_explicit_wm_only` | 2138.1 | 22326.4 | 1.0000 | 0.7619 | 0.1139 |
| `4_latent_state_only` | 2138.1 | 22326.4 | 1.0000 | 0.4431 | 0.0167 |
| `5_bounded_wm_plus_ev` | 2138.1 | 22326.4 | 1.0000 | 0.7837 | 0.1111 |
