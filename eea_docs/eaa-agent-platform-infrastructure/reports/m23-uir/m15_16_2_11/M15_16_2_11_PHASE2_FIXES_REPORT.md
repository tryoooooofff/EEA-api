# NLA M15.16.2.11 Phase 2 — Targeted Goal-Conditioning, Typed-Numeric & Entity-Binding Fixes

| Model | Params | `MathGen_Dev100` Neural (Hybrid) | `12-Class NumType Acc` | `Q-Ent Acc` | `H_Counterfactual` Neural (Pair) | `B_Entity_Gen` | `I_LongContext_4K/8K` | `E_Direction_Rev` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CandE_s44` (M10 Baseline) | 1,356,607 | — | — | — | 0.0000 (`H_b=0.0`) | 0.6111 | 0.5000 / 0.6000 | 0.6667 (Hyb 1.0) |
| `CandB_GoalCond` | 1,178,391 | **0.7300** (0.6900) | 0.1658 | 0.0025 | **0.0833** (`H_b=1.0000`) | **0.6667** | **0.5000 / 0.5000** | **0.6667** |
| `CandC_TypedNumEnt` | 1,178,391 | **0.7200** (0.7200) | 0.9372 | 0.9925 | **0.5833** (`H_b=1.0000`) | **0.6667** | **1.0000 / 0.9000** | **1.0000** |
