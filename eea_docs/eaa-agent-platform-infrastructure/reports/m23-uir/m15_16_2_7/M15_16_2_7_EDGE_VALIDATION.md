# M15.16.2.7 Pure-NumPy Edge Validation (`INT8` / `INT4`, 1 CPU Core, `prlimit` RAM)

## 1. Zero-PyTorch Runtime Bundle Sizes (`<= 1 GB` Target)

- **FP16 Bundle:** `30.09 MB`
- **INT8 Bundle (Per-Channel):** `19.172 MB` (`zh_rebal s44`: `19.168 MB`)
- **INT4 Bundle (Packed 2/byte, g=64):** `13.452 MB` (`zh_rebal s44`: `13.449 MB`)
- **Deployable INT8 + Tokenizer:** `19.62 MB` (`m15_16_2_7` excl. `.oof_caches`: `146.95 MB` << `1024 MB`)

## 2. Full 1-Core `prlimit` Edge Validation Matrix (480 Held-Out Examples + 32K Stress + 240x Soak)

| Run | Model | Quant | Cache | `prlimit` | Pass | `real_torch` | `VmHWM (MB)` | `ms/ex` | `tok/s` | F1 | EM |
|---|---|---|---|---:|:---:|:---:|---:|---:|---:|---:|---:|
| Dev120 (n=120) | latent s44 | `int8_per_channel` | True | 256 MB | True | False | 152.0 | 3450.45 | 1405.9 | 0.8032 | 0.125 |
| Dev120 (n=120) | latent s44 | `int4_packed_g64` | True | 256 MB | True | False | 151.82 | 3476.96 | 1395.2 | 0.8023 | 0.1417 |
| Dev120 (n=120) | zh_rebal s43 | `int8_per_channel` | True | 256 MB | True | False | 152.21 | 3569.82 | 1358.9 | 0.809 | 0.1667 |
| Dev120 (n=120) | zh_rebal s43 | `int4_packed_g64` | True | 256 MB | True | False | 152.21 | 3589.67 | 1351.4 | 0.815 | 0.1833 |
| Dev120 (n=120) | zh_rebal s44 | `int8_per_channel` | True | 256 MB | True | False | 152.02 | 3683.25 | 1317.0 | 0.8326 | 0.2 |
| Dev120 (n=120) | zh_rebal s44 | `int4_packed_g64` | True | 256 MB | True | False | 152.52 | 3580.55 | 1354.8 | 0.8336 | 0.2083 |
| Dev120 (n=120) | zh_rebal s45 | `int8_per_channel` | True | 256 MB | True | False | 152.37 | 3527.85 | 1375.1 | 0.7835 | 0.1417 |
| Dev120 (n=120) | zh_rebal s45 | `int4_packed_g64` | True | 256 MB | True | False | 152.19 | 3557.06 | 1363.8 | 0.7891 | 0.15 |
| Sealed200 (n=200) | zh_rebal s44 | `int4_packed_g64` | True | 256 MB | True | False | 153.52 | 3699.09 | 1359.0 | 0.8347 | 0.225 |
| Sealed200 (n=200) | zh_rebal s44 | `int8_per_channel` | False | 256 MB | True | False | 107.71 | 5414.61 | 928.4 | 0.837 | 0.225 |
| Blind160 (n=160) | zh_rebal s44 | `int4_packed_g64` | True | 256 MB | True | False | 152.73 | 3723.36 | 1337.7 | 0.8009 | 0.1375 |
| Blind160 (n=160) | zh_rebal s44 | `int8_per_channel` | False | 256 MB | True | False | 106.87 | 5381.84 | 925.5 | 0.7973 | 0.1313 |
| 32K Stress (n=8) | zh_rebal s44 | `int8_per_channel` | True | 256 MB | True | False | 150.72 | 23417.24 | 1364.5 | 0.7783 | 0.25 |
| 32K Stress (n=8) | zh_rebal s44 | `int4_packed_g64` | True | 256 MB | True | False | 150.68 | 23606.9 | 1353.5 | 0.7748 | 0.25 |
| Soak 240x (Dev120x2) | latent s44 | `int4_packed_g64` | True | 256 MB | True | False | 152.54 | 3577.91 | 1355.8 | 0.8023 | 0.1417 |
| Soak 240x (Dev120x2) | latent s44 | `int8_per_channel` | False | 256 MB | True | False | 105.94 | 5196.88 | 933.4 | 0.8032 | 0.125 |
| Soak 240x (Dev120x2) | latent s44 | `int8_per_channel` | True | 384 MB | True | False | 152.63 | 3533.53 | 1372.9 | 0.8032 | 0.125 |

## 3. Pure-NumPy Adaptive Early-Stop Depth Verification (`n=40 Dev120`, `256 MB`, `D6B`)

| Config | Mean Iters Used | `ms/ex` | `VmHWM (MB)` | F1 | EM |
|---|---:|---:|---:|---:|---:|
| `int8_max1_ts0.55` | 1.000 | 3497.6 | 149.03 | 0.8367 | 0.1250 |
| `int8_max4_ts0.55` | 1.150 | 3603.2 | 149.03 | 0.8367 | 0.1250 |
| `int8_max8_ts0.55` | 1.150 | 3542.4 | 149.03 | 0.8367 | 0.1250 |
| `int8_max8_ts0.99` | 1.300 | 3597.3 | 148.98 | 0.8335 | 0.1000 |
| `int4_max1_ts0.55` | 1.000 | 3570.0 | 150.0 | 0.8294 | 0.1250 |
| `int4_max4_ts0.55` | 1.250 | 3645.4 | 150.17 | 0.8294 | 0.1250 |
| `int4_max8_ts0.55` | 1.250 | 3682.0 | 149.98 | 0.8294 | 0.1250 |
| `int4_max8_ts0.99` | 1.275 | 3632.9 | 149.95 | 0.8294 | 0.1250 |

## 4. FP16 vs INT8 vs INT4 Parity (`n=24` `512 MB`)

| Comparison | Max Status Logit Diff | Span Decision Agreement | Status Agreement |
|---|---:|---:|---:|
| `fp16_vs_int8` | 0.0623 | 1.0000 | 1.0000 |
| `fp16_vs_int4` | 1.2448 | 0.9000 | 1.0000 |
| `int8_vs_int4` | 1.2153 | 0.9000 | 1.0000 |
