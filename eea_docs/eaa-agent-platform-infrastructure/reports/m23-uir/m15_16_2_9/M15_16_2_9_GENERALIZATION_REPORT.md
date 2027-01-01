# NLA M15.16.2.9 — Compositionality & Generalization Evaluation (`Tests A..J`)

- **Frozen Model:** `CandF_AdaptiveMathWM` (`eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_9/checkpoints/CandF_s43.pt`)

| Test Suite | `n` | `Neural_Only` EM | `Hybrid_Verified` EM | Extra Diagnostic |
| --- | ---: | ---: | ---: | --- |
| `A_Numerical_Gen` | 18 | **0.5556** | **0.5556** | — |
| `B_Entity_Gen` | 18 | **1.0000** | **1.0000** | — |
| `C_Lexical_Paraphrase` | 18 | **0.3333** | **0.3333** | — |
| `D_Structural_Distractors` | 18 | **1.0000** | **1.0000** | — |
| `E_Direction_Reversal` | 18 | **0.6667** | **1.0000** | — |
| `F_Unseen_Composition` | 15 | **0.0000** | **0.0000** | — |
| `G_Difficulty_4Step` | 15 | **0.0000** | **0.0000** | — |
| `H_Counterfactual_Pairs` | 12 | **1.0000** | **1.0000** | Exact counterfactual pair flip |
| `I_LongContext_4K` | 10 | **1.0000** | **1.0000** | Unretrieved truncated=0.0000 |
| `I_LongContext_8K` | 10 | **1.0000** | **1.0000** | Unretrieved truncated=0.0000 |
| `J_Clarify_Underdetermined` | 15 | **1.0000** | **1.0000** | — |
