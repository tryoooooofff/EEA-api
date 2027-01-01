# NLA M15.16.2.9 — Pure-NumPy INT8 / INT4 1-CPU-Core Edge Compatibility Report

- **PyTorch Reference (`Dev120`, `CandF_s43`):** `1.0000`
- **Bundle Sizes:** `FP16=39.825 MB` | `INT8=20.23 MB` | `INT4=10.825 MB`

| Quant | Split | `prlimit` | Cached Dequant | `torch` Imported? | Answer EM | `VmHWM` (MB) | Latency (`ms/ex`) |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| `INT8` | `dev120` | 256 MB | `False` | `False` | **1.0000** | 78.76 MB | 122.28 ms |
| `INT8` | `dev120` | 512 MB | `True` | `False` | **1.0000** | 109.04 MB | 46.16 ms |
| `INT8` | `sealed160` | 256 MB | `False` | `False` | **0.9938** | 79.46 MB | 114.29 ms |
| `INT8` | `blind160` | 256 MB | `False` | `False` | **0.5000** | 80.08 MB | 124.25 ms |
| `INT4` | `dev120` | 256 MB | `False` | `False` | **0.9917** | 83.02 MB | 127.82 ms |
| `INT4` | `sealed160` | 256 MB | `False` | `False` | **0.9875** | 83.73 MB | 130.77 ms |
| `INT4` | `blind160` | 256 MB | `False` | `False` | **0.4875** | 84.03 MB | 136.23 ms |
