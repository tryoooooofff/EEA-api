# NLA M15.16.2.8 — Multilingual Predicate Grounding & Parity Report

**Scope:** 3-seed evaluation (`43, 44, 45`) on `PredDev80` (`EN / ZH / Mixed`), controlled bilingual minimal-pair polysemy probes (`12` pairs), and Adaptive Working Memory long-context routing on `M15.16.2.7 LongDev120`.

## 1. Per-Language Breakdown on `PredDev80` (`CandE` / `CandF`, 3-Seed Mean)

| Language | Pred EM (Neural) | Pred EM (Hybrid) | Pred F1 | Frame EM | Frame F1 | Action Acc | Sense Acc | Schema Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EN` | 0.9928 | 0.9928 | 0.9971 | 0.2899 | 0.8838 | 0.9783 | 0.9783 | 0.9565 |
| `MIXED` | 0.8889 | 0.8889 | 0.9167 | 0.0556 | 0.7089 | 0.9444 | 0.9444 | 0.9444 |
| `ZH` | 0.8571 | 0.8571 | 0.9380 | 0.0833 | 0.6833 | 0.7976 | 0.8095 | 0.8571 |

## 2. EN vs ZH Parity Gaps

- Neural Predicate EM gap (`EN - ZH`): `+0.1357`

- Hybrid Predicate EM gap (`EN - ZH`): `+0.1357`

- Normalized Action Accuracy gap (`EN - ZH`): `+0.1807`

- Sense Disambiguation Accuracy gap (`EN - ZH`): `+0.1688`


## 3. Controlled Polysemy & Cross-Lingual Normalization Probes

- Minimal-pair polysemy (3-seed mean): `sense_acc=0.8055`, `action_acc=0.6945`, `class_acc=0.8055`

- Counterfactual compatibility verifier ROC-AUC (`PredDev80` real vs `swap_src_dst / wrong_pred / incompatible_args`): `0.6943`

- Entity-role lock rate during Adaptive WM predicate revision: `1.0000` (`100%` high-confidence argument preservation)


## 4. Adaptive WM Role-Locked Routing on `LongDev120` (`s44`)

- `Stage1_v2` baseline: `pred_em=0.5500`, `src=0.6500`, `thm=0.6917`, `dst=0.7917`, `frame_em=0.2583`

- `Adaptive WM (s1_base locked args + CandF predicate)`: `pred_em=0.6417` (`+0.0917`), `src=0.6500`, `thm=0.6917`, `dst=0.7917`, `frame_em=0.2833`
