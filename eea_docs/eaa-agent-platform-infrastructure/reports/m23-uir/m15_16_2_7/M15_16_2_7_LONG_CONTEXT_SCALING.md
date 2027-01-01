# M15.16.2.7 Long-Context Scaling Report (`512` to `32K` Tokens, Chunk Sweep & Overlap/Budget Stress)

## 1. Input-Length Scaling (`chunk_size = 512`, Boundary-Aware Chunking + Hybrid Retrieval + Recurrent WM)

| Bucket | N | Mean Input Toks | Chunk Toks | Mean Chunks | Chunk Encode (ms) | Reason (ms) | Stored Ev (B) | WM (B) | Iters | Retention | F1 | EM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_short` | 30 | 408.5 | 512 | 1.03 | 114.0 | 42.3 | 1582 | 1476 | 1.83 | 1.0000 | 0.8089 | 0.0667 |
| `B_1k_4k` | 30 | 2089.0 | 512 | 5.83 | 618.6 | 44.2 | 8039 | 2422 | 1.67 | 1.0000 | 0.7919 | 0.1333 |
| `C_4k_8k` | 30 | 5929.3 | 512 | 16.30 | 1729.3 | 41.2 | 27396 | 2458 | 1.27 | 1.0000 | 0.7727 | 0.1667 |
| `D_8k_16k` | 30 | 10977.2 | 512 | 30.40 | 3165.1 | 42.1 | 52288 | 2194 | 1.97 | 1.0000 | 0.8449 | 0.1333 |
| `S_32k_stress` | 8 | 31953.0 | 512 | 90.60 | 9092.1 | 50.8 | 156447 | 2376 | 2.00 | 1.0000 | 0.6819 | 0.1250 |

## 2. Chunk Size Sweep (`256`, `512`, `1024`, `2048`) & Boundary-Aware vs Naive Fixed Chunking (`Dev120` `n=40`)

| Config | Boundary-Aware | Chunk Toks | Mean Chunks | Encode (ms) | Traced Peak (MB) | Split Breaks | Retention | F1 | EM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `boundary_aware_c256` | True | 256 | 46.85 | 2371.1 | 9.15 | 0 | 1.0000 | 0.8111 | 0.1750 |
| `boundary_aware_c512` | True | 512 | 13.72 | 1532.4 | 3.53 | 0 | 1.0000 | 0.8111 | 0.1750 |
| `boundary_aware_c1024` | True | 1024 | 6.12 | 1813.7 | 2.33 | 0 | 1.0000 | 0.8117 | 0.1750 |
| `boundary_aware_c2048` | True | 2048 | 3.12 | 2641.0 | 2.18 | 0 | 1.0000 | 0.8117 | 0.1750 |
| `naive_fixed_c256` | False | 256 | 15.95 | 916.9 | 3.53 | 0 | 0.9938 | 0.8015 | 0.1750 |
| `naive_fixed_c512` | False | 512 | 7.55 | 917.2 | 2.31 | 0 | 1.0000 | 0.8032 | 0.2000 |

## 3. Boundary-Aware Line Overlap Sweep (`overlap_lines = 0..3`, `Dev120` `n=40`, `D1`)

| Overlap Lines | Mean Chunks | Encode (ms) | Stored Ev (B) | R@3 | Retention | F1 | EM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11.43 | 1190.7 | 17681 | 1.0000 | 1.0000 | 0.8234 | 0.2000 |
| 1 | 13.72 | 1443.4 | 23095 | 0.9875 | 1.0000 | 0.8234 | 0.2000 |
| 2 | 19.73 | 1961.2 | 31456 | 0.9313 | 1.0000 | 0.8234 | 0.2000 |
| 3 | 30.65 | 3334.5 | 54236 | 0.9062 | 0.9667 | 0.8263 | 0.2000 |

## 4. Retrieval `top_k` & Focused Snippet `max_len` Saturation Sweeps (`Dev120`, 3-Seed Mean, `D2`)

| `top_k` Chunks | Mean F1 | Mean EM | | `snippet max_len` | Mean F1 | Mean EM |
|---:|---:|---:|---|---:|---:|---:|
| `top_k_1` | 0.7701 | 0.1639 | `max_len_96` | 0.6495 | 0.0833 |
| `top_k_2` | 0.7974 | 0.1667 | `max_len_128` | 0.7260 | 0.1417 |
| `top_k_3` | 0.8072 | 0.1694 | `max_len_192` | 0.8080 | 0.1667 |
| `top_k_4` | 0.8080 | 0.1667 | `max_len_224` | 0.8080 | 0.1667 |
| `top_k_6` | 0.8081 | 0.1667 | `max_len_320` | 0.8080 | 0.1667 |
