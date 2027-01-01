# NLA M15.16.2.8 — Predicate-Centered Architecture Design & Ablation Report

**Frozen Backbone:** `S2-12M` (`12.56M` params, `d=320, L=7, H=5, V=12288`) + frozen `Stage1_v2` base (`s1_base`)  
**Train/Dev Protocol:** `PredTrain160` -> `PredDev80` across 3 seeds (`43, 44, 45`), CPU-only (`1` thread), `Sealed120` & `Blind OOD 100` completely untouched.

## 1. Architecture Candidates (A–F)

- **Candidate A (`CandA_ZeroShot` / `CandA_Finetuned`)**: Existing `Stage1_v2` biaffine head (`0` new params).

- **Candidate B (`CandB_PredicateBiaffine`, 467,656 added params)**: `320->192` bottleneck + relative-position attention + multi-scale `conv3/conv5` + dedicated predicate biaffine pointer + entity-occupation exclusion penalty (`pred_excl_alpha`).

- **Candidate C (`CandC_PredicateSemantics`, 622,175 added params)**: Candidate B + context-sensitive `[h_pred, h_left, h_right, h_global]` pooling for `semantic_class` (8), `normalized_action` (16), `predicate_sense` (20), `argument_schema` (5), `modality` (3), `tense` (3).

- **Candidate D (`CandD_JointPredArg`, 986,116 added params)**: Candidate C + FiLM-conditioned relative-position argument refinement (`arg_ctx` + `arg_U`), symmetric predicate-exclusion penalty, schema presence bias, and directionality head.

- **Candidate E (`CandE_VerifierAdaptiveWM`, 1,278,938 added params)**: Candidate D + `PredicateCompatibilityVerifier` trained with real + counterfactual frames (`swap_src_dst`, `wrong_pred_roll`, `incompatible_args_roll`) + Adaptive WM `PREDICATE` block revision loop locking high-confidence entity roles.

- **Candidate F (`CandF_Hybrid`)**: Candidate E + strictly isolated deterministic boundary guard (`trim_src_bleed`, `zh_expand_left/right`; zero neural leakage).

## 2. 3-Seed Ablation Results on `PredDev80`

| Candidate | Added Params | Pred EM | Pred F1 | Frame EM | Frame F1 | Action Acc | Sense Acc | Schema Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CandA_ZeroShot_Stage1v2` | 0 | 0.5250±0.0306 | 0.7204 | 0.0458±0.0257 | 0.6921 | — | — | — |
| `CandA_Finetuned_Stage1v2` | 0 | 0.9625±0.0102 | 0.9781 | 0.2208±0.0257 | 0.8478 | — | — | — |
| `B_pred_biaffine` | 467,656 | 0.9375±0.0102 | 0.9733 | 0.1250±0.0102 | 0.7553 | 0.0000 | 0.0000 | 0.0000 |
| `C_pred_semantic` | 622,175 | 0.9042±0.0295 | 0.9554 | 0.1208±0.0156 | 0.7509 | 0.9458 | 0.9292 | 0.9500 |
| `D_joint_pred_arg` | 986,116 | 0.9417±0.0118 | 0.9699 | 0.1583±0.0156 | 0.7992 | 0.9542 | 0.9417 | 0.9292 |
| `CandE_NoAdaptive` | 1,278,938 (inference) | 0.9375±0.0306 | 0.9728 | 0.2000±0.0468 | 0.8011 | 0.9125 | 0.9250 | 0.9208 |
| `E_pred_verifier` | 1,278,938 | 0.9375±0.0306 | 0.9704 | 0.2000±0.0468 | 0.8005 | 0.9125 | 0.9167 | 0.9208 |
| `CandF_Hybrid_NeuralPlusDet` | 1,278,938 + det guard | 0.9375±0.0306 | 0.9704 | 0.2000±0.0468 | 0.8005 | 0.9125 | 0.9167 | 0.9208 |

## 3. Backward Compatibility Check on `M15.16.2.7 LongDev120` (`s44`, single-window `<=512` tok)

- Direct `Stage1_v2` baseline: `pred_em=0.5500`, `frame_em=0.2583`, `src_em=0.6500`, `thm_em=0.6917`, `dst_em=0.7917`.
- Raw `CandE` `arg_delta` replacement (before WM role-locking): `pred_em=0.6250`, `frame_em=0.1167`, `src_em=0.3667`, `dst_em=0.3750` (diagnostic showing `PredTrain160` short-sentence `arg_delta` underfits `512`-token `LongDev120` entity slots).
- **Phase 4 Role-Locked Adaptive WM Routing** (`s1_base` locked `[0..2]` + `CandE/F` `[3]`): **`pred_em=0.6250 (CandE) / 0.6417 (CandF)`**, **`frame_em=0.2833`**, preserving `src_em=0.6500`, `thm_em=0.6917`, `dst_em=0.7917` (**zero entity-slot regression**; see `phase4_consistency_and_wm.json`).
