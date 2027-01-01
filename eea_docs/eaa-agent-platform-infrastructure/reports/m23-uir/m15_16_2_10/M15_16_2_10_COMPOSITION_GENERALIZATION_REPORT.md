# NLA M15.16.2.10 — Compositional Generalization Battery (`Tests A..J + G5`)

- **Frozen Model:** `CandE_44` (`CandE_AdaptiveDAG_VarBind`) vs M15.16.2.9 `CandF_s43`

| Suite | `n` | M15.16.2.9 `CandF_s43` | M15.16.2.10 `Neural_Only` | M15.16.2.10 `Hybrid_Verified` | Delta (M10 - M9) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `A_Numerical_Gen` | 18 | 0.5556 | **0.5000** | **0.5000** | -0.0556 |
| `B_Entity_Gen` | 18 | 1.0000 | **0.6111** | **0.6111** | -0.3889 |
| `C_Lexical_Paraphrase` | 18 | 0.3333 | **0.5556** | **0.5556** | +0.2223 |
| `D_Structural_Distractors` | 18 | 1.0000 | **1.0000** | **1.0000** | +0.0000 |
| `E_Direction_Reversal` | 18 | 0.6667 | **0.6667** | **1.0000** | +0.0000 |
| `F_Unseen_Composition` | 15 | 0.0000 | **0.1333** | **0.1333** | +0.1333 |
| `G_Difficulty_4Step` | 15 | 0.0000 | **0.0000** | **0.0000** | +0.0000 |
| `H_Counterfactual_Pairs` | 12 | 1.0000 | **0.0000** | **0.0000** | -1.0000 |
| `I_LongContext_4K` | 10 | 1.0000 | **0.5000** | **0.5000** | -0.5000 |
| `I_LongContext_8K` | 10 | 1.0000 | **0.6000** | **0.6000** | -0.4000 |
| `J_Clarify_Underdetermined` | 15 | 1.0000 | **1.0000** | **1.0000** | +0.0000 |
| `G5_Depth5_Chains` | 12 | 0.0000 | **0.0000** | **0.0000** | +0.0000 |
