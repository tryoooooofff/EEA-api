# M15.16.2.7 Chinese & Multilingual Long-Context Diagnosis and Rebalancing Fix

## 1. Root Cause: Tokenizer Byte-Fallback & Baseline Under-Weighting

| Language | Byte-Fallback Rate | Baseline `neural_only` F1 (`Dev120`) | Rebalanced `zh_rebal` `s44` F1 (`Dev120`) | Rebalanced `zh_rebal` `s44` F1 (`Sealed200`) | Rebalanced `zh_rebal` `s44` F1 (`Blind160`) |
|---|---:|---:|---:|---:|---:|
| `en` | 0.0231 | 0.8470 | **0.8546** | **0.8531** | **0.7956** |
| `zh` | 0.0501 | 0.7527 | **0.7947** | **0.8221** | **0.7974** |
| `mixed` | 0.0247 | 0.8472 | **0.9042** | **0.8313** | **0.7944** |

## 2. 3-Seed `zh_rebal` (`2.2x` Chinese Loss Weight, 26 Epochs) Summary (`D1` & `D5`)

- **Dev120 (3-seed):** Neural `0.1667 EM / 0.8080 F1` (vs baseline `0.1111 / 0.7837`); Hybrid `0.2500 EM / 0.8188 F1` (`s44` reaches **`0.2000 / 0.8326` neural**, **`0.2833 / 0.8464` hybrid**).
- **Sealed200 (3-seed frozen):** Neural **`0.2383 EM / 0.8380 F1`** (up `+9.33 pp EM`, `+3.51 pp F1` over baseline); Hybrid **`0.2583 EM / 0.8465 F1`**.
- **Blind160 (3-seed frozen OOD):** Neural **`0.1396 EM / 0.8065 F1`**, achieving near-exact cross-lingual parity (`en=0.7956`, `zh=0.7974`, `mixed=0.7944`).

## 3. Baseline Construction-Level F1 Breakdown (`Dev120`)

| Construction | Baseline Neural F1 |
|---|---:|
| `en_long_ambiguous` | 0.8295 |
| `en_long_contradiction_override` | 0.8422 |
| `en_long_cross_chunk` | 0.8507 |
| `en_long_f_distractor` | 0.8910 |
| `en_long_g_delayed_dep` | 0.8934 |
| `en_long_i_multilingual` | 0.9119 |
| `en_long_k_early_stop` | 0.7459 |
| `en_long_l_evidence_retrieval` | 0.7709 |
| `en_long_missing_destination` | 0.3611 |
| `en_long_missing_source` | 0.5000 |
| `en_long_unresolved_coref` | 1.0000 |
| `mixed_long_contradiction_override` | 0.7494 |
| `mixed_long_cross_chunk` | 0.9077 |
| `mixed_long_f_distractor` | 0.8530 |
| `mixed_long_i_multilingual` | 0.9000 |
| `mixed_long_k_early_stop` | 0.9821 |
| `mixed_long_missing_source` | 0.6907 |
| `zh_ba_long` | 0.8021 |
| `zh_bei_long` | 0.6240 |
| `zh_cong_xiang_long` | 0.4500 |
| `zh_gei_you_long` | 0.6660 |
| `zh_long_ambiguous` | 0.4048 |
| `zh_long_contradiction_override` | 0.6323 |
| `zh_long_f_distractor` | 0.8967 |
| `zh_long_g_delayed_dep` | 0.8119 |
| `zh_long_i_multilingual` | 0.7858 |
| `zh_long_k_early_stop` | 0.8475 |
| `zh_long_l_evidence_retrieval` | 0.8431 |
| `zh_long_missing_destination` | 0.8761 |
| `zh_long_unresolved_coref` | 0.6131 |
