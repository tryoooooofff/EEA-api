# NLA M15.16.2.10 — Pure-NumPy INT8 / INT4 1-CPU-Core Edge Compatibility Report

- **PyTorch Reference (`CandE_s44`):** `CM_Dev60=0.8167` | `MG_Dev120=0.9417`
- **Bundle Sizes:** `FP16=39.655 MB` | `INT8=20.17 MB` | `INT4=10.817 MB`

| Quant | Split | `prlimit` | Cached Dequant | `torch` Imported? | Answer EM | `VmHWM` (MB) | Latency (`ms/ex`) |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| `INT8` | `cm_dev60` | 256 MB | `False` | `False` | **0.8167** | 78.85 MB | 159.58 ms |
| `INT8` | `cm_dev60` | 512 MB | `True` | `False` | **0.8167** | 108.21 MB | 47.25 ms |
| `INT8` | `cm_sealed80` | 256 MB | `False` | `False` | **0.7375** | 79.29 MB | 151.11 ms |
| `INT8` | `cm_blind80` | 256 MB | `False` | `False` | **0.1250** | 80.91 MB | 137.42 ms |
| `INT8` | `mg_dev120` | 256 MB | `False` | `False` | **0.9417** | 79.71 MB | 147.95 ms |
| `INT4` | `cm_dev60` | 256 MB | `False` | `False` | **0.8000** | 82.89 MB | 186.18 ms |
| `INT4` | `cm_sealed80` | 256 MB | `False` | `False` | **0.7625** | 83.7 MB | 170.38 ms |
| `INT4` | `cm_blind80` | 256 MB | `False` | `False` | **0.1000** | 84.23 MB | 193.75 ms |
