# NLA M15.16.2.8 — Pure-NumPy INT8 / INT4 Edge Runtime & Profiling Report

**Edge Constraints:** `1 CPU core` (`OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1`), zero PyTorch inside worker, `256 MB` (`prlimit --as=268435456`) and `512 MB` (`prlimit --as=536870912`) memory limits.

## 1. Bundle Sizes (`CandE s44`: Frozen `S2-12M` + `s1_base` + Predicate Module)

- Total Parameters: `15,425,417` (`11,234,944` linear params quantized)

- `FP16` bundle: `27.164 MB` (gitignored / non-edge reference)

- `INT8` (per-channel) bundle: `17.532 MB`

- `INT4` (packed `g=64`) bundle: `12.542 MB`


## 2. PyTorch FP32 vs Pure-NumPy INT8 / INT4 Parity & `prlimit` Measurements

| Runtime / Precision | Split | Prlimit | Cache Dequant | `VmHWM` (MB) | `ms / ex` | Pred EM | PT Pred Agree | Action Acc | Sense Acc |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `PyTorch FP32` | `dev80` | — | — | — | 36.3 | 0.9375 | 1.0000 | 0.9375 | 0.9375 |
| `PyTorch FP32` | `sealed120` | — | — | — | 37.4 | 0.9333 | 1.0000 | 0.8833 | 0.9000 |
| `int8_per_channel` | `dev80` | 256 MB | `False` | 65.15 | 226.8 | 0.9375 | 1.0000 | 0.9375 | 0.9375 |
| `int4_packed_g64` | `dev80` | 256 MB | `False` | 64.96 | 215.2 | 0.9250 | 0.9875 | 0.9375 | 0.9250 |
| `int4_packed_g64` | `sealed120` | 256 MB | `False` | 65.73 | 217.1 | 0.9417 | 0.9917 | 0.8917 | 0.9167 |
| `int8_per_channel` | `dev80` | 512 MB | `True` | 102.84 | 58.2 | 0.9375 | 1.0000 | 0.9375 | 0.9375 |
| `int8_per_channel` | `sealed120` | 512 MB | `True` | 103.75 | 57.5 | 0.9333 | 1.0000 | 0.8750 | 0.9000 |