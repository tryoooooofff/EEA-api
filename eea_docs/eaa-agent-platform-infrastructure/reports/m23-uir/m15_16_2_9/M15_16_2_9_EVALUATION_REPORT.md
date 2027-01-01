# NLA M15.16.2.9 — Final Frozen Sealed160 & Blind OOD160 Evaluation (`Mode-Separated`)

- **Frozen Selected Model:** `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_9/checkpoints/CandF_s43.pt` (frozen on Dev120 prior to touching Sealed/Blind)

> **Strict Separation:** `Neural_Only` scores use SymPy solely as a non-repairing calculator; `Hybrid_Verified` (CandG) runs bounded rule-verified checks; `Deterministic_Only` (`M15_5`) and `Oracle_IR_UpperBound` (`gold_ir -> SymPy`) are reported in separate rows.


## 1. Overall Accuracy Across `Sealed160` (In-Distribution) & `Blind OOD160` (Unseen Entities + OOD 3-4 Step Chains)

| System / Mode | `Sealed160` (`n=160`) | `Blind OOD160` (`n=160`) |
| --- | ---: | ---: |
| `Deterministic_Only (M15_5)` | 0.0750 | 0.1125 |
| `CandA (M15_13_Full_ABCDEF Baseline)` | 0.1812 | 0.1625 |
| `CandB_DirectPredTransfer (Neural_Only)` | 0.2188 | 0.1125 |
| `CandC_PredCondQuantity (Neural_Only)` | 0.3000 | 0.2000 |
| `CandD_JointRelEquation (Neural_Only)` | 0.3375 | 0.2250 |
| `CandE_CompositionalDAG (Neural_Only)` | 0.9313 | 0.4938 |
| **`CandF_AdaptiveMathWM (Neural_Only)`** | **0.9938** | **0.5000** |
| **`CandG (CandF + Hybrid_Verified)`** | **1.0000** | **0.5188** |
| `Oracle_IR_UpperBound (Diagnostic Only — NOT Model)` | 1.0000 | 1.0000 |

## 2. `CandF_Neural_Only` Breakdown by Language & Family

- **Sealed160 by language:** `{'en': 1.0, 'mixed': 0.9811, 'zh': 1.0}`
- **Blind OOD160 by language:** `{'en': 0.5, 'mixed': 0.5, 'zh': 0.5}`

| Family | `Sealed160` | `Blind OOD160` |
| --- | ---: | ---: |
| `clarification_contradiction` | 1.0000 | 1.0000 |
| `conditional_branch` | 1.0000 | 1.0000 |
| `entity_transfer_conservation` | 1.0000 | 0.0000 |
| `numeric_role_filtering` | 1.0000 | 1.0000 |
| `percentage_and_reverse` | 1.0000 | 1.0000 |
| `predicate_polarity_direction` | 0.9444 | 0.5556 |
| `rate_time_accumulation` | 1.0000 | 0.0000 |
| `ratio_and_partition` | 1.0000 | 0.0000 |
| `sequential_multi_step_dag` | 1.0000 | 0.0000 |
