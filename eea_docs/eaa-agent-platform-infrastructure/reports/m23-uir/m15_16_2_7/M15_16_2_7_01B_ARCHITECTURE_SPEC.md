# M15.16.2.7 Quantified `NLA Edge 0.1B` Architecture Specification

> **CRITICAL METHODOLOGY SEPARATION:**
> - **Measured Real Trained Runtime (`S2-12M` + Modules = `~17.6M` params):** Proven end-to-end semantic F1/EM & memory (`105–153 MB` VmHWM) across `Dev120`, `Sealed200`, `Blind160`, and `32K` stress.
> - **Measured `0.1B` (`100.05M`) Hardware Proxy (`RESOURCE SIMULATION PROXY (UNTRAINED WEIGHTS) — ZERO SEMANTIC CLAIMS`):** Measures real Linux `prlimit` RAM & 1-core latency of the target `0.1B` layer geometry.

## 1. Target `NLA Edge 0.1B` Geometry (`100,045,440` Total Parameters)

- **Backbone:** `d_model=640`, `L=16`, `n_heads=10` (`head_dim=64`), `ffn_dim=2560`, `vocab_size=24,000` (expanded CJK/EN BPE to reduce `zh` `5.01%` byte-fallback) -> `94,045,440` params.
- **Modules:** `6,000,000` params.
- **Weights Footprint:** FP32 `381.64 MB` | FP16 `190.82 MB` | INT8 `98.27 MB` | **INT4 `53.43 MB`**.

## 2. Empirical `4K` & `8K` Chunked Streaming `O(1)` RAM Proof (`D6A`, `RESOURCE SIMULATION PROXY — ZERO SEMANTIC CLAIMS`)

| Run (`mode_chunk_len_prlimit`) | Chunks | Total Tokens | Pass | `VmHWM (MB)` | Elapsed (s) | EvidenceStore (B) |
|---|---:|---:|:---:|---:|---:|---:|
| `int4_c256_4k_p256MB` | 16 | 4096 | True | 151.49 | 12.23 | 2048 B |
| `int4_c256_8k_p256MB` | 32 | 8192 | True | 151.28 | 26.03 | 4096 B |
| `int4_c128_4k_p256MB` | 32 | 4096 | True | 151.38 | 15.26 | 4096 B |
| `int4_c128_8k_p256MB` | 64 | 8192 | True | 151.35 | 31.56 | 8192 B |
| `int8_c256_4k_p384MB` | 16 | 4096 | True | 174.45 | 12.94 | 2048 B |
| `int8_c256_8k_p384MB` | 32 | 8192 | True | 175.59 | 26.01 | 4096 B |

## 3. Full `0.1B` Chunk Size x `prlimit` Feasibility Matrix (`P5B`)

| Config | Pass | `VmHWM (MB)` | `ms / chunk` | Projected `4K` (s) | Projected `16K` (s) |
|---|:---:|---:|---:|---:|---:|
| `int8_streaming_c128_p256MB` | **FAIL (OOM)** | — | — | — | — |
| `int8_streaming_c128_p384MB` | True | 162.97 | 455.4 | 14.57 | 58.28 |
| `int8_streaming_c128_p512MB` | True | 162.95 | 454.4 | 14.54 | 58.17 |
| `int8_streaming_c256_p256MB` | **FAIL (OOM)** | — | — | — | — |
| `int8_streaming_c256_p384MB` | True | 173.1 | 869.5 | 13.91 | 55.65 |
| `int8_streaming_c256_p512MB` | True | 173.16 | 858.3 | 13.73 | 54.93 |
| `int8_streaming_c512_p256MB` | **FAIL (OOM)** | — | — | — | — |
| `int8_streaming_c512_p384MB` | True | 210.82 | 1663.1 | 13.30 | 53.22 |
| `int8_streaming_c512_p512MB` | True | 210.81 | 1695.1 | 13.56 | 54.24 |
| `int4_streaming_c128_p256MB` | True | 151.27 | 537.8 | 17.21 | 68.83 |
| `int4_streaming_c128_p384MB` | True | 151.35 | 437.3 | 14.00 | 55.98 |
| `int4_streaming_c128_p512MB` | True | 151.34 | 447.7 | 14.33 | 57.31 |
| `int4_streaming_c256_p256MB` | True | 151.33 | 825.9 | 13.21 | 52.86 |
| `int4_streaming_c256_p384MB` | True | 151.29 | 767.6 | 12.28 | 49.13 |
| `int4_streaming_c256_p512MB` | True | 151.29 | 788.5 | 12.62 | 50.47 |
| `int4_streaming_c512_p256MB` | **FAIL (OOM)** | — | — | — | — |
| `int4_streaming_c512_p384MB` | True | 180.81 | 1443.7 | 11.55 | 46.20 |
| `int4_streaming_c512_p512MB` | True | 180.68 | 1527.3 | 12.22 | 48.87 |
