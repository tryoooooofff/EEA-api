# M15.16.2.8 Data Card — `PredGround460`

- **Total Examples:** `460` (`Train=160`, `Dev=80`, `Sealed=120`, `Blind OOD=100`)
- **Leakage Audit:** `all_overlaps_zero = True` (`0` text, `0` paraphrase-group, and `0` entity overlap across all 6 split pairs).
- **Annotation Audit:** `120/460` (`26.1%`) programmatically verified with `0` errors.
- **Blind OOD Unseen Lemmas:** `20` completely unseen surface predicates (`conveys, halts, pushes, relays, remits, reports, reroutes, suspends, takes in, was handed off, was passed on, 中止, 划拨, 叫停, 扣留, 改派, 暂扣, 核验并放行, 转付, 重新调拨`).
- **Sealed/Blind Secrecy:** Labels stored strictly in `.private_labels/` (gitignored) until checkpoint freeze.

## Split Language Breakdown

| Split | Count | `en` | `zh` | `mixed` |
|---|---:|---:|---:|---:|
| `train` | 160 | 92 | 56 | 12 |
| `dev` | 80 | 46 | 28 | 6 |
| `sealed` | 120 | 69 | 42 | 9 |
| `blind` | 100 | 58 | 32 | 10 |

## Schema & Semantic Hierarchy
- **5 Typed Argument Schemas:** `TRANSFER_3ARG, RECEPTIVE_3ARG, COMM_3ARG, MOVEMENT_3ARG, BINARY_ACTOR_TARGET` (do NOT collapse 2-arg creation/causation/hold/charge actions into 3-arg transfer).
- **8 Semantic Classes:** `TRANSFER, COMMUNICATION, RECEPTION, MOVEMENT, CREATION_MOD, ACQUISITION_HOLD, CAUSATION, CHARGE_RESOURCE`.
- **16 Normalized Actions & 20 Context-Sensitive Senses:** Preserves `send` vs `deliver` vs `receive`, plus polysemous senses of `transfer`, `send`, `receive`, `pass`, `hold`, `move`, `deliver`, `charge`.
