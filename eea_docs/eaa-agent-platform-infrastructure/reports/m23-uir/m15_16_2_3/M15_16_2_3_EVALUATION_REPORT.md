# NLA M15.16.2.3 Role-Centered Semantic Grounding Evaluation Report

**Execution Guard**: `CUDA_VISIBLE_DEVICES=""`, `torch.device("cpu")`, zero accelerator probing.
**Artifacts**: `phase3_dev_experiments.json`, `phase5_downstream_probe.json`, `phase6_sealed_and_blind_results.json`.

---

## 1. Phase 3 Dev (`n=120`) — 3 Frozen Encoders x 6 Neural Architectures

| Frozen Encoder | Architecture | Params | Frame EM | Core F1 | Status Macro-F1 | Rev Disamb Acc | Pair AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `frozen_s2_12m` | `B1_mean_pool` | `1,171,376` | `0.1667` | `0.8194` | `0.7217` | `0.6310` | `0.5558` |
| `frozen_s2_12m` | `B2_single_attn` | `1,377,136` | `0.2667` | `0.8369` | `0.8476` | `0.6071` | `0.5305` |
| `frozen_s2_12m` | `B3_multi_query4` | `1,378,096` | `0.2333` | `0.8487` | `0.8543` | `0.6310` | `0.5455` |
| `frozen_s2_12m` | `B4_m16_2_2_F` | `1,070,576` | `0.1333` | `0.7847` | `0.7128` | `0.7500` | `0.6478` |
| `frozen_s2_12m` | `B5_m16_2_2_H2` | `1,132,016` | `0.1167` | `0.7965` | `0.7033` | `0.7857` | `0.6575` |
| **`frozen_s2_12m`** | **`R1_role_grounding`** | **`1,831,158`** | **`0.3083`** | **`0.8446`** | **`0.9296`** | **`0.8810`** | **`0.8562`** |
| `exp6_joint_top3` | `B1_mean_pool` | `1,171,376` | `0.1667` | `0.7949` | `0.7918` | `0.6667` | `0.5753` |
| `exp6_joint_top3` | `B2_single_attn` | `1,377,136` | `0.2000` | `0.8167` | `0.8876` | `0.7143` | `0.5808` |
| `exp6_joint_top3` | `B3_multi_query4` | `1,378,096` | `0.1917` | `0.7942` | `0.8951` | `0.7738` | `0.6740` |
| `exp6_joint_top3` | `B4_m16_2_2_F` | `1,070,576` | `0.1583` | `0.7474` | `0.7446` | `0.6786` | `0.5951` |
| `exp6_joint_top3` | `B5_m16_2_2_H2` | `1,132,016` | `0.1583` | `0.7308` | `0.8608` | `0.7857` | `0.6719` |
| `exp6_joint_top3` | `R1_role_grounding` | `1,831,158` | `0.1667` | `0.7947` | `0.9426` | `0.9167` | `0.9300` |
| `exp8_joint_full` | `B1_mean_pool` | `1,171,376` | `0.1667` | `0.7285` | `0.5897` | `0.7262` | `0.5968` |
| `exp8_joint_full` | `B2_single_attn` | `1,377,136` | `0.2250` | `0.8365` | `0.8093` | `0.7024` | `0.5827` |
| `exp8_joint_full` | `B3_multi_query4` | `1,378,096` | `0.2333` | `0.8337` | `0.7952` | `0.6310` | `0.5482` |
| `exp8_joint_full` | `B4_m16_2_2_F` | `1,070,576` | `0.1667` | `0.7672` | `0.7461` | `0.7143` | `0.6508` |
| `exp8_joint_full` | `B5_m16_2_2_H2` | `1,132,016` | `0.1750` | `0.7472` | `0.7769` | `0.7381` | `0.6413` |
| `exp8_joint_full` | `R1_role_grounding` | `1,831,158` | `0.2333` | `0.8355` | `0.9183` | `0.8333` | `0.7982` |

### Dev Ablations & 3-Seed Stability (`frozen_s2_12m`)
| Variant / Seed | Frame EM | Core F1 | Status Macro-F1 | Rev Disamb Acc | Pair AUC | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `R1_role_grounding` (s43) | `0.3083` | `0.8446` | `0.9296` | `0.8810` | `0.8562` | Best Dev composite (`0.6483`) |
| `R1_role_grounding` (s44) | `0.2000` | `0.7540` | `0.8883` | `0.8452` | `0.8011` | Seed variance on boundary EM |
| `R1_role_grounding` (s45) | `0.2417` | `0.8467` | `0.9296` | `0.8929` | `0.8593` | Reproduces high F1 & rev acc |
| **3-Seed Mean ± SD** | **`0.2500 ± 0.045`** | **`0.8151 ± 0.043`** | **`0.9158 ± 0.020`** | **`0.8730 ± 0.020`** | **`0.8389 ± 0.027`** | Stable role & status accuracy |
| `R1_no_relpos` | `0.1167` | `0.7669` | `0.8610` | `0.8810` | `0.7804` | **-19.2 pp Frame EM** without rel-pos |
| `R1_vproj` | `0.1583` | `0.8060` | `0.9537` | `0.9405` | `0.9090` | **-15.0 pp Frame EM** with learned `v_proj` |
| `R1_no_span_prior` | `0.2667` | `0.8226` | `0.9296` | `0.8929` | `0.8407` | Span-prior aids role F1 & EM |
| `R1_no_rel_loss` | `0.2917` | `0.8560` | `1.0000` | `0.7262` | `0.5865` | **-27.0 pp AUC** without `L_rel` |
| `R2_attn_conv_span` (Diag) | `0.2417` | `0.8378` | `0.9768` | `0.8929` | `0.8416` | `dest_em +10pp`, `src_em -9pp` |

---

## 2. One-Time Frozen Evaluation — `Sealed Held-out (n=200)` & `Blind OOD (n=160)`

Evaluated in a single un-retuned pass (`phase6_sealed_and_blind_results.json`) with 1,000-bootstrap 95% CIs.

### A. Sealed Held-out (`n=200`, Unseen Domains & Combinations)
| Model | Frame EM `[95% CI]` | Core F1 `[95% CI]` | Status F1 | Rev Acc | Pair AUC | EN / ZH / Mixed EM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `frozen | B1_mean_pool` | `0.2050 [0.150, 0.265]` | `0.8110 [0.785, 0.837]` | `0.7611` | `0.7007` | `0.5967` | `0.201 / 0.200 / 0.238` |
| `frozen | B2_single_attn` | `0.2200 [0.160, 0.285]` | `0.8142 [0.790, 0.840]` | `0.9030` | `0.5918` | `0.5891` | `0.269 / 0.044 / 0.286` |
| `frozen | B5_m16_2_2_H2` | `0.1350 [0.090, 0.185]` | `0.7007 [0.673, 0.728]` | `0.7279` | `0.7279` | `0.6269` | `0.179 / 0.044 / 0.048` |
| `frozen | R1_no_relpos` | `0.2000` | `0.7663` | `0.8660` | `0.8299` | `0.7734` | — |
| `frozen | R1_s43` | `0.2050 [0.150, 0.265]` | `0.8217 [0.792, 0.849]` | `0.9079` | `0.8231` | `0.7305` | `0.276 / 0.022 / 0.143` |
| `frozen | R1 (s43/44/45 mean)` | `0.2217` (`0.205-0.235`) | `0.8005` (`0.762-0.822`) | `0.9388` | `0.8208` | `0.7379` | — |
| **`exp6 | R1_s43`** | **`0.3050 [0.245, 0.370]`** | `0.8212 [0.793, 0.849]` | `0.8967` | **`0.8367`** | **`0.7779`** | **`0.336 / 0.222 / 0.286`** |
| `exp8 | R1_s43` | `0.2150 [0.155, 0.275]` | **`0.8273 [0.799, 0.853]`** | `0.8791` | `0.8231` | `0.7551` | `0.299 / 0.000 / 0.143` |

### B. Blind OOD (`n=160`, Strictly Unseen Verb Lemmas & Unseen Construction Combos)
| Model | Frame EM `[95% CI]` | Core F1 `[95% CI]` | Status F1 | Rev Acc | Pair AUC | EN / ZH / Mixed EM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `frozen | B1_mean_pool` | `0.1375 [0.088, 0.194]` | `0.7814 [0.750, 0.816]` | `0.6433` | `0.6903` | `0.5734` | `0.178 / 0.000 / 0.176` |
| `frozen | B2_single_attn` | **`0.2375 [0.175, 0.306]`** | **`0.8253 [0.798, 0.854]`** | `1.0000` | `0.7080` | `0.6794` | `0.308 / 0.000 / 0.294` |
| `frozen | B5_m16_2_2_H2` | `0.0688 [0.031, 0.113]` | `0.6792 [0.650, 0.706]` | `0.7234` | `0.7257` | `0.6091` | `0.103 / 0.000 / 0.000` |
| `frozen | R1_no_relpos` | `0.0813` | `0.6937` | `1.0000` | `0.9292` | `0.8832` | — |
| `frozen | R1_s43` | `0.1625 [0.106, 0.219]` | `0.7907 [0.763, 0.821]` | `0.9397` | `0.7965` | `0.7442` | `0.234 / 0.000 / 0.059` |
| `frozen | R1 (s43/44/45 mean)` | `0.1708` (`0.138-0.213`) | `0.7807` (`0.766-0.791`) | `0.9701` | `0.8230` | `0.7737` | — |
| `exp6 | R1_s43` | `0.1688 [0.113, 0.231]` | `0.8009 [0.775, 0.829]` | `0.9610` | **`0.8496`** | **`0.8235`** | `0.224 / 0.028 / 0.118` |
| `exp8 | R1_s43` | `0.1875 [0.131, 0.250]` | `0.8162 [0.791, 0.842]` | `0.8406` | `0.7876` | `0.7148` | `0.252 / 0.000 / 0.176` |

### C. Separate Non-Neural Diagnostic Baseline (`RULE_DIAGNOSTIC_NON_NEURAL`)
Kept strictly separate from neural scores:
- **Dev (`120`)**: `status_acc = 0.9917`, `frame_em = 0.1750` (matches clean EN SVO/passive/recipient patterns via hardcoded regexes; `0%` on Chinese, mixed, relative, coref, conditional, and cross-sentence).
- **Sealed (`200`)**: `status_acc = 0.9850`, `frame_em = 0.1700`.
- **Blind OOD (`160`)**: `status_acc = 0.9875`, `frame_em = 0.1562`.

---

## 3. Construction Subset Highlights (`exp6 | R1` Sealed & `frozen | R1` Blind OOD)

- **Passive (`en_passive_by`)**: `exp6 | R1` Sealed `frame_em=0.400`, `core_f1=0.905`; Blind OOD `frame_em=0.417`, `core_f1=0.866` (vs M15.16.2.2's `0.00` `cos_acc` on `direction_reversal`).
- **Recipient (`en_recipient_verb`)**: `exp8 | R1` Sealed `core_f1=0.816`, `frame_em=0.200`; `frozen | R1` Blind OOD `core_f1=0.744`, `frame_em=0.250` (major source of residual role swaps).
- **Chinese (`zh_svo`, `zh_ba_bei`)**: `exp6 | R1` Sealed `zh frame_em=0.222`, `core_f1=0.687`; Blind OOD `zh frame_em=0.028`, `core_f1=0.634` (`0.000` on `frozen | R1`).
- **Underspecified (`MISSING_*`, `AMBIGUOUS`, `UNRESOLVED_COREF`)**: `status_macro_f1 = 0.908–0.970` Sealed / `0.940–1.000` Blind OOD.

---

## 4. Phase 5 — Downstream `M15.16.2` `Dev60` Probe (`Held-out140` Untouched)

36-step CPU comparison (`phase5_downstream_probe.json`) augmenting `ContextualSemanticNetV2` with frozen `rg_frozen_s2_12m_R1_role_grounding_s43.pt` via a compact trainable adapter:

| Probe Run (`steps=36`, CPU) | Loss (`0->36`) | Raw/Ver EM | Intent | Goal Op Acc | EN / Mixed / ZH Acc | Cond / OpArg / Para Acc | Train Sec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m16_2_baseline_s2_36steps` | `33.73 -> 3.09` | `0.1000` | `0.5833` | `0.2088` | `0.160 / 0.063 / 0.053` | `0.333 / 0.083 / 0.200` | `10.1s` |
| `m16_2_role_grounded_R1_36steps` | `32.66 -> 3.10` | **`0.1500`** | `0.5833` | **`0.2527`** | **`0.200 / 0.125 / 0.105`** | **`0.500 / 0.167 / 0.400`** | `11.2s` |

*Note*: Both runs remain at `entity_binding_acc = 0.0` / `numeric_grounding_acc = 0.0` at 36 steps because `M15.16.2` requires full downstream training (`500+` steps), so this probe confirms directional/operator/paraphrase signal lift rather than full downstream completion.
