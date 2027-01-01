# NLA M15.16.2.10 — One-Shot Sealed & Blind OOD Evaluation + Data Separation Proof

- **Frozen Checkpoint:** `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_10/checkpoints/CandE_s44.pt` (`sha256: 778cc6bc4382abb9b32ead17c34e8ada28d18e752e66ac6f4bff572a6214f9be`)

- **Heldout 140q SHA256:** `0ed79e6eb304c87639fd27da1ebb199c190b9d1c463591eb9439aeb7101752b7` (untouched)

- **Text Overlap (Train/Dev vs Sealed/Blind/Heldout):** `0` | **Signature Overlap (Train/Dev vs CompMath Blind OOD80):** `0` / `0`

| Split | `n` | `Det_Only` | `M15.16.2.9 CandF_s43` | `M15.16.2.10 Neural_Only` | `M15.16.2.10 Hybrid_Verified` | `M10 Depth>=4` | `Oracle IR` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CompMath_Sealed80` | 80 | 0.1750 | 0.1625 | **0.7375** | **0.7375** | **0.4000** | 1.0000 |
| `CompMath_BlindOOD80` | 80 | 0.0250 | 0.0000 | **0.0875** | **0.0875** | **0.0968** | 1.0000 |
| `MathGround_Sealed160` | 160 | 0.0750 | 0.9938 | **0.9563** | **0.9563** | **—** | 1.0000 |
| `MathGround_BlindOOD160` | 160 | 0.1125 | 0.5000 | **0.5125** | **0.5312** | **0.0000** | 1.0000 |
| `M15_16_2_Heldout140q` | 140 | 0.0500 | 0.3857 | **0.1786** | **0.1786** | **—** | — |
