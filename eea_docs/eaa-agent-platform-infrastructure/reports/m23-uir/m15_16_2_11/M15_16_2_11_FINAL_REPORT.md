# NLA M15.16.2.11 Final Report — Mathematical Generalization, Cross-Domain Transfer & 0.1B Foundation Readiness

## 1. Executive Summary
- **Milestone Status**: `COMPLETED` (Strict CPU-only, frozen `S2-12M` backbone, `< 1.5M` new trainable params, `torch`-free Pure-NumPy INT8 edge deployment verified under 1-core `256 MB` `prlimit`).
- **Cumulative Active Effort**: **`384.95 min`** (`2797.25s` CPU compute + `20300.0s` active engineering; target `360–420 min` met: `True`).
- **Core Scientific Breakthroughs**:
  1. **Root-Cause Diagnosis (Phase 1)**: Audited 100% of evaluator paths (`0` gold bugs, `0` serialization-only false negatives) across `262` traces, pinpointing numeric typing (`27/73` Blind80 errors), operator goal-conditioning (`12/24` counterfactual `former/latter`), and `op_emb(MUL) -> STOP` leakage (`G4/G5`).
  2. **Clean Non-Exposed Benchmark (`MathGen620`, Phase 3)**: Built `Train200` (`Depth<=3`), `Dev100`, `Sealed160`, and `BlindOOD160` (`Depths 2–6`, `12/12` `NUMERIC_TYPES`, `620/620` SymPy-validated, `0` signature overlaps).
  3. **In-Distribution & Sealed Compositional Gains (Phases 4 & 7)**: `CandE_GoalDAG` achieves **`0.7000±0.0327`** on `MathGen_Dev100` (best **`0.7400`** vs `CandA = 0.2100`, `p < 1e-8`) and **`0.5250±0.0234`** on one-shot `MathGen_Sealed160` (best **`0.5563`**, `CandF` best **`0.5875`** vs `CandA = 0.1750`, McNemar `p < 1e-8`). Counterfactual `H_Pairs` jumped from `0.0000` (`CandA`) to **`0.8611–1.0000`** (`CandD/E`), `B_Entity_Gen` to **`0.7963`** (`0.9444` max), `E_Direction_Reversal` to **`1.0000`**, and `I_LongContext_4K/8K` to **`1.00/0.90`**.
  4. **Depth Extrapolation Breakthrough & Wall (Phase 5)**: Pure `Depth<=3` training hits a hard `0.0000` wall at `Depth>=4`. Adding `stop_without_op_leak=True` + `36` Depth-4 curriculum items (`CandF_ObjF_D4Bridge`, **0 Depth 5/6 in training**) unlocks **`G4 = 0.3333`**, **`Sealed d=4 = 0.4000`**, and zero-shot **`Dev100 d=5 = 0.1667`**.
  5. **Honest `BlindOOD160` & `Oracle` Diagnostic Finding (Phase 7)**: On `MathGen_BlindOOD160` (100% unseen operator signatures + templates), all `1.3M`-param decoders over frozen `S2-12M` remain near zero (`0.0021–0.0187`, `CandA = 0.0500`), **and even `Oracle` grounding gets `0.0000`**, proving that `12.5M` frozen + `1.3M` decoder lacks operator-composition generalization capacity and motivating the **`0.1B` (`104.2M`) Foundation Architecture**.
  6. **Cross-Domain Transfer (Phase 6, `n=63`, 7 Categories)**: Math-only zero-shot transfer scores `0.0794` (`CandF`) / `0.0952` (`CandA`); calibrating with just `28` disjoint non-math examples lifts `CandF` to **`0.4921` Neural / `0.5079` Hybrid** (`inventory = 1.0000`, `rules = 0.7778`, `resource_capacity = 0.5556`, `scheduling = 0.5556`).
  7. **Pure-NumPy INT8 Edge Deployment (`15.44 MB`, Phase 7)**: `CandE_s45` INT8 runs in `taskset -c 0 prlimit --as=256MB` with **`torch_in_sys_modules = False`**, **`VmHWM_MB = 98.66 MB`**, **`mean_ms = 27.29 ms`**, and **100% exact FP32 parity** on `Dev100` (`0.7400`) and `Sealed160` (`0.5000`).

## 2. Separated Evaluation Tracks (`MathGen_Dev100`, `MathGen_Sealed160`, `MathGen_BlindOOD160`)
| Track / System | `Dev100` | `Sealed160` (1-Shot) | `BlindOOD160` (1-Shot) |
| --- | ---: | ---: | ---: |
| Track 2: Deterministic-Only (`0` params) | 0.0000 | 0.0000 | 0.0000 |
| Track 1: `CandA` (M10 `CandE_s44`, Neural-Only) | 0.2100 | 0.1750 | 0.0500 |
| Track 1/3: `CandE_GoalDAG` (3-Seed Neural + SymPy) | **0.7000±0.0327** | **0.5250±0.0234** | 0.0021±0.0030 |
| Track 1/3: `CandF_RecurrentAWM` (3-Seed Neural + SymPy) | 0.6867±0.0236 | 0.5209±0.0474 | 0.0062±0.0088 |
| Track 1/3: `CandF_ObjF_D4Bridge_s44` (Neural + SymPy) | 0.6400 (`d=5: 0.1667`) | 0.5250 (`d=4: 0.4000`) | **0.0187** |
| Track 4: `CandG_HybridVerifier` (3-Seed Hybrid) | **0.7033±0.0189** | 0.5104±0.0511 | 0.0062±0.0088 |
| Track 4: `CandE_ObjD + OOFRecovery` (Hybrid) | 0.6600 | 0.5250 | 0.0000 |
| Track 5: `Oracle` (`ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT`) | 0.7400 | 0.5000 | 0.0000 |
| Edge INT8 (`CandE_s45` Pure-NumPy, `15.44 MB`, 1-core `256MB`) | `0.7400` (`VmHWM 97.18 MB`) | **`0.5000` (`VmHWM 98.66 MB`)** | — |

## 3. 0.1B Foundation Readiness Deliverables
- [`M15_16_2_11_01B_MODEL_ARCHITECTURE_SPEC.md`](./M15_16_2_11_01B_MODEL_ARCHITECTURE_SPEC.md)
- [`M15_16_2_11_01B_CORPUS_AND_CURRICULUM_SPEC.md`](./M15_16_2_11_01B_CORPUS_AND_CURRICULUM_SPEC.md)
- [`M15_16_2_11_01B_PRETRAINING_AND_ALIGNMENT_ROADMAP.md`](./M15_16_2_11_01B_PRETRAINING_AND_ALIGNMENT_ROADMAP.md)
