# NLA M15.16.2.10 — Equation DAG & Variable-Binding Architecture Report (3-Seed Mean)

- **Frozen Backbone:** `S2-12M` (`12.56M`) + `M15.16.2.8 D_joint_pred_arg` (`cand_D_s44.pt`)

- **Training Corpus:** `360` pure `PredMathIR` (`Train240 + CompMath120`) + `100` `m15_16_2_train` (`<=2` steps), **strictly Depth <= 3 (`0` Depth-4/5 training examples!)**


| Candidate | Params (<=1.5M) | `MG_Dev120` EM | `CM_Dev60` EM | `CM_Dev60` Eq EM | **`CM_Dev60` Depth >=4 (Zero-Shot)** | `m16_dev60` EM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CandA (CandA_FlatEquation)` | 642,124 | 0.4584 | **0.1166** | 0.1166 | **0.0000** | 0.0889 |
| `CandB (CandB_SeqEquation)` | 755,900 | 0.9611 | **0.7111** | 0.7111 | **0.0000** | 0.1722 |
| `CandC (CandC_TypedEquationDAG)` | 958,374 | 0.9305 | **0.7500** | 0.7445 | **0.3056** | 0.1945 |
| `CandD (CandD_GoalDirectedDAG)` | 1,081,481 | 0.9361 | **0.8000** | 0.8000 | **0.4722** | 0.1889 |
| `CandE (CandE_AdaptiveDAG_VarBind)` | 1,356,607 | 0.9389 | **0.7667** | 0.7278 | **0.4722** | 0.1611 |

- **Frozen Selected Checkpoint:** `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_10/checkpoints/CandE_s44.pt` (`sha256: 778cc6bc4382abb9...`, `CM_Dev60 by_depth={'1': 0.95, '2': 1.0, '3': 0.6667, '4': 0.5, '5': 0.5}`)
