# M15.8 Baseline and Architecture Audit (`M15_8_BASELINE_AND_ARCHITECTURE_AUDIT.md`)

**Date (UTC):** `2026-12-04`  
**Branch:** `arena/ae3c428d-eea` (base `main` `4914298530fec8de768ae5bea1fa45182cf7b578`)  
**Workspace Isolation:** `training/nla/m23-uir/m15_8/` & `reports/m23-uir/m15_8/`

---

## 1. Baseline Availability & Lineage Selection (Part 0.1)

| Priority Candidate | Availability on Disk | Exact Verification Status | Decision |
|---|---|---|---|
| 1. **M15.6 N4** (`N4_seed*.pt`, `m15_6_planner_model.py`) | **`MISSING`** | Historical only (`29.67% ± 1.70%` Normal, `30.17% ± 2.09%` Thinking, `33.00%` seed43); cannot be reproduced or claimed. | Not usable |
| 2. **M15.5 DualMode** (`M15_5_DualMode-seed43.pt` + `M15_3_C4-seed43.pt`) | **`PARTIAL`** (`M15_5_DualMode-seed43.pt` `81b79a5e...` `638,796 B` present; base `M15_3_C4-seed43.pt` `MISSING`) | `DualModeControlHead` (`156,731` params) requires frozen `M15_3_C4` encoder (`model.e5.init_episode`), which is absent. | Not runnable standalone |
| 3. **M15.3 C4** (`M15_3_C4-seed*.pt`) | **`MISSING`** (`m15_3/checkpoints/` has only `baselines/M15_V3_Full_repro-seed43-meta.json`) | Cannot load `M15_3_C4`. | Not usable |
| 4. **M14 Stage 2 (`S2-12M + A3 + E5_CorefCombined`)** | **`VERIFIED_EXACT`** | All weights, tokenizers, and runtime verified live on CPU (`stage2_infer.py` + `stage0_baseline_audit.json`). | **Selected as verified neural baseline `A0`** |

**Honest Lineage Statement:** Because M15.6 N4 and M15.3 C4 checkpoints are absent on disk (and M15.7 is abandoned as a reproducibility baseline), **M15.8 establishes a new verified experiment lineage starting from `A0 = M14 Stage 2 (S2-12M + A3_adapter_replay + E5_CorefCombined)`** (`19,376,799` total parameters), paired with M15.5's surviving deterministic `ExecutionLedger`, `GoalInventory`, `m13_tools`, `WorkingMemory`, and `CompletionGate`, plus M15.7's surviving `m15_7_schema.py` / `m15_7_validator.py` as engineering references.

---

## 2. Verified Asset Inventory & Checksums (Part 0.2)

| Asset | Path | Size (Bytes) | SHA-256 |
|---|---|---:|---|
| `s2_12m_kaggle_14m_infer_fp16.zip` | `training/nla/m23-uir/m14/stage2/checkpoints/s2_12m_kaggle_14m_infer_fp16.zip` | 33,255,247 | `a604e35aa81a7f8e70a94eebb6b10d0c2b1336a7cb7ac111d41f3e734e6fc037` |
| `stage7_A3_adapter_replay_seed17.pt` | `training/nla/m23-uir/m14/stage2/checkpoints/stage7_A3_adapter_replay_seed17.pt` | 4,415,629 | `752c654b33abb9ada0b10ec95fcb8df9eef58c4ddcb7e9a35e671b20390efbe3` |
| `E5_CorefCombined-seed43.pt` | `training/nla/m23-uir/m13_rel/checkpoints/E5_CorefCombined-seed43.pt` | 6,700,695 | `6411d8909e7a250b7ca073531a587e17906a6cb082bc9235c56963c471febafe` |
| `E5_MicroCoT-seed43.pt` | `training/nla/m23-uir/m14/stage2/checkpoints/E5_MicroCoT-seed43.pt` | 11,244,747 | `8ea399f87faf60423129fced1c7409bb59246e80f0d45cf49b347e0c5001113d` |
| `M15_5_DualMode-seed43.pt` | `training/nla/m23-uir/m15_5/checkpoints/M15_5_DualMode-seed43.pt` | 638,796 | `81b79a5ec2357f251b6dcf2a4318019079304e3f5468e55e5a4ffc71ac5e3264` |
| `s2_bilingual_12k.json` | `training/nla/m23-uir/m14/stage2/tokenizers/s2_bilingual_12k.json` | 473,685 | `fbe3424c9418923896d1488cad9342a4c2ebc528eab921538b3022260c2c2a02` |
| `E5_CorefCombined-tokenizer.json` | `training/nla/m23-uir/m13_rel/checkpoints/E5_CorefCombined-tokenizer.json` | 42,325 | `bae4e5c9d7cb965937c92684cd533eea6224a3a9902005b793f1688906ac0727` |
| `m15_5_blind_120q_annotations.jsonl` | `training/nla/m23-uir/m15_5/data/m15_5_blind_120q_annotations.jsonl` | 124,802 | `3d7ade91bcff2204599f828c7de9454e8248a19641b280d21150f5f112903fda` |
| `m15_6_train.jsonl` | `training/nla/m23-uir/m15_6/data/m15_6_train.jsonl` | 2,869,639 | `58bb1d30905f18a12fcb98acfdaf08930087327b05e0df46a55f752dd7d3467a` |
| `m15_6_corpus_dev.jsonl` | `training/nla/m23-uir/m15_6/data/m15_6_corpus_dev.jsonl` | 661,393 | `6afed9f49b11f9fe2224f5ebff9e2bf33ea260de7f2a7b520f2ef3750be954d2` |

### `A0` (`S2-12M + A3 + E5_CorefCombined`) Configuration & Environment
- **Backbone:** `S2-12M` Bidirectional RoPE Transformer (`vocab=12,288`, `d_model=320`, `n_layers=7`, `n_heads=5`, `ffn_dim=1,280`, `max_seq_len=512`, `16,611,968` params, `13,781,745` pretraining tokens).
- **Bridge + Core:** `A3_adapter_replay` (`1,098,944` params) + `E5_CorefCombined` (`1,665,887` params) -> `19,376,799` total params.
- **Optimizer State:** Not stored in inference-only `fp16` `S2-12M` / `A3` / `E5` checkpoints.
- **Runtime Hardware:** `2` CPU cores (`torch 2.15.0+cu132`, CPU mode), `3.8 GiB` RAM, `0 B` swap.

---

## 3. Baseline Live Evaluation Results (`VERIFIED`)

| Model / Engine | Benchmark | Exact Completion | Elapsed | Breakdown Highlights |
|---|---|---:|---:|---|
| **`A0` Neural (`M14 S2-12M + A3 + E5`)** | `m15_5_blind_120q` (120) | **`7 / 120 (5.83%)`** | `3.13 s` | `control=6/10 (60%)`, `multi_output=1/25 (4%)`, `sequential=0/25`, `combined=0/25`, `multi_entity=0/15`, `partial=0/10`, `ambiguous=0/10` |
| **`M15.5 Deterministic-Only`** | `m15_5_blind_120q` (120) | **`57 / 120 (47.50%)`** | `0.07 s` | `multi_output=20/25 (80%)`, `control=6/10`, `sequential=14/25 (56%)`, `combined=6/25 (24%)`, `multi_entity=0/15 (0%)` |
| **`M15.5 Deterministic-Only`** | `m15_6_corpus_dev` (651) | **`319 / 651 (49.00%)`** | `0.21 s` | `coreference=0/14`, `implicit_casual=0/36`, `negation_condition=0/14`, `sequential_chain=0/20`, `sequential_varied=0/48`, `ambiguous_missing=0/25`, `single_goal=54/153 (35.3%)` |

*(Reproduced via `m15_8_stage0_baseline_and_failure_audit.py` -> `reports/m23-uir/m15_8/stage0_baseline_audit.json`.)*
