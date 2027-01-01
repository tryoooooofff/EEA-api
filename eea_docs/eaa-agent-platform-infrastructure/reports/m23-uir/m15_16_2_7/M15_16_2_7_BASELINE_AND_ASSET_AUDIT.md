# NLA M15.16.2.7 Phase 0 — Baseline Reproduction & 0.1B Methodology Audit

- **Git:** `arena/1da1aa1e-eea` at `6e09954`
- **Release:** `NLA-M15.16.2.6-CalibratedEdge-v1.0` (`https://github.com/tryoooooofff/EEA/releases/tag/NLA-M15.16.2.6-CalibratedEdge-v1.0`)
- **M15.16.2 Held-out140 SHA-256 (untouched):** `0ed79e6eb304c87639fd27da1ebb199c190b9d1c463591eb9439aeb7101752b7`
- **S2-12M SHA-256:** `a604e35aa81a7f8e70a94eebb6b10d0c2b1336a7cb7ac111d41f3e734e6fc037`

## Protected SHA256SUMS Verification
- `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_3/SHA256SUMS`: **31 OK**, 0 fail, 0 missing
- `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_4/SHA256SUMS`: **37 OK**, 0 fail, 0 missing
- `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_5/SHA256SUMS`: **66 OK**, 0 fail, 0 missing
- `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_6/SHA256SUMS`: **46 OK**, 0 fail, 0 missing

## Reproduced M15.16.2.6 Baselines
- **Pure-NumPy INT8 (`256 MB prlimit`, 1 core, `torch_loaded=False`):**
  - `neural_threshold`: Dev120=0.4/0.9233 (VmHWM=105.29 MB, 43.588 ms/ex)
  - `det_evidence`: Dev120=0.425/0.9302, Zh80=0.175/0.7943, Dev_v2_100=0.39/0.9062 (VmHWM=105.08 MB)
- **PyTorch 3×3 (`Stage1_v2` → `Cand E_v3`):** Dev120={'stage1_v2_3seed_em': 0.3361, 'cand_E_v3_3x3_em': 0.3148, 'cand_E_v3_3x3_f1': 0.913}, Dev_v2_100={'stage1_v2_3seed_em': 0.2933, 'cand_E_v3_3x3_em': 0.3311, 'cand_E_v3_3x3_f1': 0.8984}

## 0.1B Audit Verdict
- M15.16.2.6 0.1B benchmarks used **0 trained weights** (pure synthetic `rng(43)` exact-shape resource proxy, `T=32..512` single-pass encoder).
- Only `S2-12M` (`12.56M`) + `Stage1_v2` (`1.8M`) + `Cand E_v3` (`1.7M`) = `~16.1M` params are legitimately trained.

## S2-12M Unchunked Full-Context Scaling (1 CPU Core, Pure-NumPy INT8)
| Limit | T | Passed | Latency (ms) | VmHWM (MB) | Attn FP32 (MB) |
|---:|---:|:---:|---:|---:|---:|
| 256 MB | 128 | True | 219.36 | 91.68 | 0.31 |
| 256 MB | 256 | True | 279.6 | 101.26 | 1.25 |
| 256 MB | 512 | True | 465.16 | 126.28 | 5.0 |
| 256 MB | 1024 | False | - | - | - |
| 256 MB | 2048 | False | - | - | - |
| 256 MB | 4096 | False | - | - | - |
| 512 MB | 128 | True | 211.11 | 91.78 | 0.31 |
| 512 MB | 256 | True | 264.93 | 101.29 | 1.25 |
| 512 MB | 512 | True | 477.32 | 126.3 | 5.0 |
| 512 MB | 1024 | True | 1032.91 | 191.12 | 20.0 |
| 512 MB | 2048 | False | - | - | - |
| 512 MB | 4096 | False | - | - | - |
