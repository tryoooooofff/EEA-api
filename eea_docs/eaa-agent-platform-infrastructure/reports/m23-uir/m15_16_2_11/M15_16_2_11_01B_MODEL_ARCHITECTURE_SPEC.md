# NLA M15.16.2.11 — 0.1B Foundation Model Architecture Specification (`~104.2M` Params)

## 1. Empirical Justification from M15.16.2.11
- Frozen `S2-12M` (`12.56M`) + `CandE_GoalDAG` (`1.29M` trainable params) achieves **`0.7000±0.0327`** on `MathGen_Dev100` (best **`0.7400`**, `Depth 1–3 = 0.83–0.96`) and **`0.5250±0.0234`** on one-shot `MathGen_Sealed160` (vs `CandA = 0.1750`, McNemar `p < 1e-8`), while running in Pure-NumPy INT8 (`15.44 MB`) at **`98.66 MB` `VmHWM`** (`27.29 ms/item`) under 1-core `256 MB` `prlimit`.
- **Crucial Scaling Finding (Phase 7 `Oracle` Diagnostic)**: Injecting 100% gold quantity-level grounding (`q_role`, `q_numtype`, `q_ent`, `q_state`) into `CandE_s45` yields **`0.0000` on `MathGen_BlindOOD160`** (`0.5000` on `MathGen_Sealed160`), proving the primary bottleneck on unseen operator compositions (`MUL>DIV`, `SUB>ADD>DIV`, `ADD>PCT_ADD`) is **operator-composition capacity & joint backbone-decoder co-adaptation**, NOT surface quantity classification.
- **Crucial Structural Finding (Phases 4–5)**:
  - Removing `step_pos_emb` / `t/MAX_STEPS` alone is insufficient if `continue_head` receives `op_emb(MUL)` (`stop_without_op_leak=True` eliminates `MUL -> STOP` spurious shortcuts).
  - Recurrent AWM working-memory refinement (`CandF_RecurrentAWM`) + controlled Depth-4 curriculum (`Obj_F`) unlocks **`G_Difficulty_4Step = 0.3333`**, **`Sealed d=4 = 0.4000`**, and zero-shot **`d=5 = 0.1667`**.

## 2. Target `0.1B` (`104.2M` Parameter) Architecture Budget
| Component | Dimensions / Hyperparameters | Params (`M`) | Mobile INT8 / INT4 Footprint |
| --- | --- | ---: | ---: |
| Shared Bilingual SentencePiece Embedding (`V=32,768`, tied LM head) | `V=32768, d=768` | `25.17M` | `24.0 MB` / `12.6 MB` |
| Bilingual RoPE + SwiGLU + RMSNorm Backbone (`L=14, H=12, hd=64`) | `d=768, d_ff=2048, 14 layers` | `70.82M` | `67.5 MB` / `35.4 MB` |
| Predicate-Quantity Graph Cross-Attention & 12-Class Numeric Grounder | `d_dec=384, 4 heads, 12-class ntype` | `4.15M` | `4.0 MB` / `2.1 MB` |
| Goal-Conditioned Recurrent AWM DAG Decoder (`stop_without_op_leak=True`) | `d_dec=384, 2-pass AWM GRU + dynamic slot cursor` | `3.86M` | `3.7 MB` / `1.9 MB` |
| OOF Error-Recovery & SymPy Verifier Gate | `12-dim feature MLP + structural verifier` | `0.20M` | `0.2 MB` / `0.2 MB` |
| **Total 0.1B Foundation Model** | **End-to-end co-trained (`104.20M`)** | **`104.20M`** | **`~99.4 MB` INT8 / `~52.2 MB` INT4** |

## 3. Edge Runtime Target (`< 512 MB` Mobile / Embedded RAM)
- **Target `VmHWM` under 1-core `prlimit`**: **`< 220 MB` (INT4)** / **`< 340 MB` (INT8)** via row-wise INT8/INT4 quantization (`torch`-free Pure-NumPy / C++ NEON runtime).
- **Mandatory Architectural Invariants**:
  1. Zero `t/MAX_STEPS` or absolute `step_pos_emb` in recurrent/continue heads.
  2. `stop_without_op_leak=True`: `continue_head` reads ONLY `post_uncons_pool`, `h_goal`, `h_uncov`, and `post_stats` — never `op_emb(prev_op)`.
  3. Dynamic intra-step `first_uncons` cursor updates between `slot_i=0` and `slot_i=1`.
  4. Native 12-class `NUMERIC_TYPES` + `FRACTION` atomic scanner + explicit `GOAL_ENT` conditioning.
