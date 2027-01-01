# NLA M15.16.2 Phase 1 Audit — Fresh Rebuild Foundation & Asset Verification

- **Declaration**: **FRESH REBUILD** (`M15.16.2`), NOT a recovery of the unrecovered M15.16 or missing M15.15 artifacts.
- **Branch / Starting Commit**: `arena/1da1aa1e-eea` / `3544c5dbc781a4189b6b2f48acbbf1397fbcaba1`
- **Resource Policy**: CPU-only (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`)
- **Root Policy Installed**: `AGENTS.md` (`043575db03920062052d9dc041c93406189471bfaa2bfc364f7001cd638b9336`) + canonical `eaa-agent-platform-infrastructure/agent.md` Section 14 (`31e13c0503ae9ac4567848dc1fc5acd2ee62cb91f0fea7e6c07a39cb06678ee5`)

## Verified Starting Assets
| Asset | Bytes | SHA-256 | Verified Match |
|---|---:|---|---|
| `s2_12m_kaggle_14m_infer_fp16.zip` | `33,255,247` | `a604e35aa81a7f8e70a94eebb6b10d0c2b1336a7cb7ac111d41f3e734e6fc037` | `True` |
| `s2_bilingual_12k.json` (`12,288` vocab) | `473,685` | `fbe3424c9418923896d1488cad9342a4c2ebc528eab921538b3022260c2c2a02` | `True` |
| `M15_5_DualMode-seed43.pt` | `638,796` | `81b79a5ec2357f251b6dcf2a4318019079304e3f5468e55e5a4ffc71ac5e3264` | `True` |
| `M15.13` Modules A–D (`4` `.pt` files) | — | Recorded in `phase1_audit.json` | `True` |
| `M15.14` Modules C–D (`2` `.pt` files) | — | Recorded in `phase1_audit.json` | `True` |

- **S2-12M Verified Parameters**: `encoder_params = 12,564,160` (`embedding = 3,932,800`, `transformer = 8,631,360`), `d_model = 320`, `n_layers = 7`, `n_heads = 5`, CPU encode latency `13.08 ms`.
- **Reproduced `m15_14_heldout_80q.jsonl` (`N=80`)**:
  - `M15_14 Exp1 ABCD`: **`45 / 80 (0.5625)`**
  - `M15_14 Exp2`: **`44 / 80 (0.5500)`**
- **Unavailable Historical Assets**: Original `M15.15` and `M15.16` artifacts are absent from `0ad4a40`; `M15.16.2` initializes cleanly from `S2-12M` + `M15.14` components and authors completely new datasets (`m15_16_2_*`) with a new sealed held-out hash.
