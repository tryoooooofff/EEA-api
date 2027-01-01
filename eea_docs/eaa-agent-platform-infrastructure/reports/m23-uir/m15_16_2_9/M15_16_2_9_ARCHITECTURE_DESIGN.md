# NLA M15.16.2.9 — Controlled CPU Architecture Experiments (`Candidates A -> G`, 3 Seeds)

- **Frozen Backbone:** `S2-12M` (`12.56M`) + `M15.16.2.8 D_joint_pred_arg` (`cand_D_s44.pt`) | **Train Corpus:** `476` examples


## 1. Ablation Progression on `MathGround680 Dev120` (3-Seed Mean)

| Candidate | Trainable Params | `Dev120` Answer EM | Multi-Step EM | Op Acc |
| --- | ---: | ---: | ---: | ---: |
| `CandA (M15_13_Full_ABCDEF)` | — | 0.2000 | — | — |
| `CandB (CandB_DirectPredTransfer)` | 370,513 | **0.2611** | 0.0000 | 0.5351 |
| `CandC (CandC_PredCondQuantity)` | 819,958 | **0.3500** | 0.0085 | 0.5532 |
| `CandD (CandD_JointRelEquation)` | 927,682 | **0.4000** | 0.0000 | 0.6270 |
| `CandE (CandE_CompositionalDAG)` | 1,142,866 | **0.9611** | 1.0000 | 0.9766 |
| `CandF (CandF_AdaptiveMathWM)` | 1,457,362 | **0.9944** | 1.0000 | 0.9982 |
| `CandG (Hybrid_Verified over CandF)` | 1,457,362 | **0.9944** | — | — |

## 2. Frozen Winner (`CandF_s43`) Cross-Benchmark Generalization (`Neural_Only`)

- `MathGround_Dev120`: `1.0000` (Hybrid Verified: `1.0000`)
- `m15_16_2_dev_60q`: `0.4000` (vs baseline `0.2167`)
- `m15_13_dev_22`: `0.0909` (vs baseline `0.5000`)
- `m15_8_dev_80q`: `0.0000` (vs baseline `0.1875`)
