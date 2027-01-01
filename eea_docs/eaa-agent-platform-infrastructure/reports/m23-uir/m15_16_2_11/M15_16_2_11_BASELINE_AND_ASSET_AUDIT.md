# NLA M15.16.2.11 — Baseline Reproduction & Historical Asset Audit

- **Git Branch / HEAD:** `arena/1da1aa1e-eea` @ `134e06c` (`CUDA_VISIBLE_DEVICES=""`, strict CPU-only)
- **M15.16.2.10 Release Persistence Completed:** [`NLA-M15.16.2.10-MathComp-v1.0`](https://github.com/tryoooooofff/EEA/releases/tag/NLA-M15.16.2.10-MathComp-v1.0) (`59/59 SHA256SUMS OK`, clean-directory INT8 `cm_dev60 = 0.8167`, `VmHWM = 78.62 MB`, `torch=False`)

## 1. Historical Checksums & Asset Integrity

| Asset Suite | Verified | Total | Status |
| --- | ---: | ---: | --- |
| `m15_16_2` | 25 | 25 | PASS |
| `m15_16_2_7` | 57 | 57 | PASS |
| `m15_16_2_8` | 47 | 47 | PASS |
| `m15_16_2_9` | 66 | 66 | PASS |
| `m15_16_2_10` | 59 | 59 | PASS |

## 2. Exposed Historical Evaluation Registry (Do NOT Reuse as Fresh OOD)

- **`m15_16_2_heldout_140q.jsonl`** (`sha256: 0ed79e6eb304c87639fd27da1ebb199c190b9d1c463591eb9439aeb7101752b7`): **`EXPOSED — HISTORICAL DIAGNOSTIC`** (accessed in M15.16.2.10; frozen and excluded from M15.16.2.11 training/selection/OOD).
- **`m15_16_2_8`, `m15_16_2_9`, `m15_16_2_10` Sealed/Blind datasets:** **`EXPOSED — HISTORICAL DIAGNOSTIC`**.

## 3. Baseline Reproduction (Frozen Dev Sets)

- `M15.16.2.9 CandF_s43` on `MathGround Dev120`: **`1.0000`**
- `M15.16.2.10 CandE_s44` on `MathGround Dev120`: **`0.9417`** (`eq_em=0.9417`)
- `M15.16.2.10 CandE_s44` on `CompMath Dev60`: **`0.8167`** (`by_depth={'1': 0.95, '2': 1.0, '3': 0.6667, '4': 0.5, '5': 0.5}`)

## 4. Reusable Components for 0.1B Foundation Readiness

- **`S2-12M (m14/stage2)`:** KEEP AS COMPATIBLE ENCODER BASELINE ONLY — 12.56M bilingual RoPE encoder works well at 12k vocab, but 0.1B needs larger vocab (eliminating Chinese byte-fallback) & native long-context/local+global or decoder-only architecture.
- **`Biaffine Span + Role Grounding (m15_16_2_3)`:** REUSE DESIGN PATTERN — span-level quantity/entity extraction & biaffine boundary scoring are directly useful for structured semantic grounding.
- **`Working Memory & OOF Calibration (m15_16_2_4..2_6)`:** REUSE SELECTIVELY — slot-based RAM Working Memory + OOF confidence calibration remain core, while global broadcast updates must stay entity-selective.
- **`Long-Context Retrieval (m15_16_2_7)`:** REUSE DESIGN PATTERN — windowed SSD/chunk retrieval keeps 1-core RAM < 85MB at 4K-32K tokens.
- **`Predicate-Centered Representation (m15_16_2_8 D_joint_pred_arg)`:** REUSE CONCEPT — explicit predicate/role/direction decoupling is valuable; 0.1B should internalize predicate semantics into pretraining + lightweight heads.
- **`PredMathIR v2/v3 & Symbolic Verifier (m15_16_2_9..2_10)`:** KEEP OUTSIDE NEURAL BACKBONE AS VERIFIABLE EXECUTOR/AUDIT — 100% deterministic SymPy rational executor & 7-check DAG verifier; extend with semantic-vs-graph validity distinction.
- **`CompositionalDAGReasoner CandE_s44 (m15_16_2_10)`:** REUSE & REPAIR — step-index-free continue_head + clause-cursor attention enabled depth 4-5 extrapolation, but goal-mask conditioning on local_op_head, typed numeric grounding, and entity-preserving variable binding must be fixed.
