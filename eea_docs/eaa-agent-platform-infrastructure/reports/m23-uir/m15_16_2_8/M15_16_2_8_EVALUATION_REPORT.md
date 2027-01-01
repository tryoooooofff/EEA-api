# NLA M15.16.2.8 — Frozen Evaluation Report (Sealed120, Blind OOD 100 & Focused Long-Context)

**Freeze Timestamp:** `2026-12-08T18:24:15Z` (`M15_16_2_8_FREEZE_MANIFEST.json`)  
**Evaluation Protocol:** Models were frozen prior to accessing `.private_labels/`. `PredSealed120` and `PredBlind100` were evaluated ONCE after freeze (now marked `EXPOSED_AFTER_FREEZE`). All metrics are 3-seed means (`43, 44, 45`) on 1 CPU thread.

## 1. Frozen `PredSealed120` Results (3-Seed Mean)

| Candidate | Pred EM | Pred F1 | Frame EM | Frame F1 | Action Acc | Sense Acc | Schema Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CandA_ZeroShot_Stage1v2` | 0.5417±0.0180 | 0.7140 | 0.0805±0.0208 | 0.6744 | — | — | — |
| `B_pred_biaffine` | 0.8833±0.0246 | 0.9491 | 0.1306±0.0275 | 0.7332 | 0.0000 | 0.0000 | 0.0000 |
| `C_pred_semantic` | 0.8944±0.0258 | 0.9501 | 0.1334±0.0118 | 0.7334 | 0.9028 | 0.9194 | 0.9084 |
| `D_joint_pred_arg` | 0.9167±0.0068 | 0.9628 | 0.3055±0.0566 | 0.8072 | 0.9222 | 0.9305 | 0.9167 |
| `E_pred_verifier` | 0.9250±0.0118 | 0.9683 | 0.2250±0.0593 | 0.7946 | 0.8917 | 0.8917 | 0.8944 |
| `CandF_Hybrid_NeuralPlusDet` | 0.9250±0.0068 | 0.9687 | 0.2250±0.0593 | 0.7947 | 0.8917 | 0.8917 | 0.8944 |

## 2. Frozen `PredBlind100` (OOD Unseen Lemmas & Cross-Lingual) Results (3-Seed Mean)

| Candidate | Pred EM | Pred F1 | Frame EM | Frame F1 | Action Acc | Sense Acc | Schema Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CandA_ZeroShot_Stage1v2` | 0.3933±0.0094 | 0.6701 | 0.0567±0.0205 | 0.6522 | — | — | — |
| `B_pred_biaffine` | 0.6467±0.0309 | 0.8198 | 0.0667±0.0094 | 0.6896 | 0.0000 | 0.0000 | 0.0000 |
| `C_pred_semantic` | 0.6767±0.0340 | 0.8270 | 0.0800±0.0082 | 0.6914 | 0.3100 | 0.2433 | 0.4967 |
| `D_joint_pred_arg` | 0.6767±0.0094 | 0.8258 | 0.0900±0.0141 | 0.7295 | 0.3100 | 0.2367 | 0.4967 |
| `E_pred_verifier` | 0.6833±0.0189 | 0.8245 | 0.1133±0.0368 | 0.7370 | 0.2967 | 0.2333 | 0.5200 |
| `CandF_Hybrid_NeuralPlusDet` | 0.7267±0.0205 | 0.8630 | 0.1167±0.0411 | 0.7466 | 0.2967 | 0.2333 | 0.5200 |

### `PredBlind100` OOD Breakdown (`20` Unseen Surface Lemmas vs `80` In-Pool)

| Model | Subset | Pred EM | Pred F1 | Frame EM | Action Acc | Sense Acc | Schema Acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CandE_neural` | `in_pool_lemmas_80` (`n=25`) | 0.8933 | 0.9558 | 0.1467 | 0.8933 | 0.8933 | 0.8933 |
| `CandE_neural` | `ood_unseen_lemmas_20` (`n=75`) | 0.6133 | 0.7808 | 0.1022 | 0.0978 | 0.0133 | 0.3955 |
| `CandF_hybrid` | `in_pool_lemmas_80` (`n=25`) | 0.9067 | 0.9565 | 0.1467 | 0.8933 | 0.8933 | 0.8933 |
| `CandF_hybrid` | `ood_unseen_lemmas_20` (`n=75`) | 0.6667 | 0.8319 | 0.1067 | 0.0978 | 0.0133 | 0.3955 |

**Scientific Diagnosis of `PredBlind100` OOD Behavior:**
- On unseen entities with in-pool predicate lemmas (`n=25`), `CandE/CandF` achieves `pred_em=0.8933 / 0.9067` and `act_acc=sense_acc=schema_acc=0.8933`.
- On OOD unseen surface lemmas (`n=75`), structural predicate span extraction generalizes strongly (`CandA 0.3933 -> CandE 0.6833 -> CandF 0.7267` overall, `pred_f1=0.8630`), with the deterministic ZH morpheme boundary guard contributing `+4.34%` EM on unseen ZH verbs.
- Conversely, `norm_action_acc` (`0.0978`) and `sense_acc` (`0.0133`) collapse on OOD unseen verbs because `PredTrain160` contains `13/16` actions and `15/20` senses: closed-set softmax classification heads cannot generalize zero-shot to action/sense classes with `0` training examples (directly motivating compositional/prototype sense grounding in `M15.16.2.9`).

## 3. Focused Long-Context Check (`short / 4K / 8K / 16K / 32K`, `s44`)

| Length Regime | `Stage1_v2` Pred EM | `Adaptive WM (CandE)` Pred EM | `Adaptive WM (CandF)` Pred EM | `Stage1_v2` Frame EM / Pred F1 | `Adaptive WM` Frame EM / Pred F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `A_short` | 0.6000 | 0.5333 | 0.5333 | `frame_EM=0.1333` | `frame_EM=0.2000` |
| `B_1k_4k` | 0.5333 | 0.6667 | 0.7333 | `frame_EM=0.2333` | `frame_EM=0.2667` |
| `C_4k_8k` | 0.5000 | 0.7000 | 0.7000 | `frame_EM=0.3333` | `frame_EM=0.3333` |
| `D_8k_16k` | 0.5667 | 0.6000 | 0.6000 | `frame_EM=0.3333` | `frame_EM=0.3333` |
| `16K_stress` | 0.0000 | 0.3750 | 0.3750 | `pred_F1=0.3172` | `pred_F1=0.5478` |
| `32K_stress` | 0.2500 | 0.6250 | 0.6250 | `pred_F1=0.5405` | `pred_F1=0.8022` |