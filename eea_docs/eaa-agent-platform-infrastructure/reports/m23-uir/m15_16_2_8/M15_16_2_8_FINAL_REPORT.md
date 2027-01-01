# NLA M15.16.2.8 — Final Report: Predicate-Centered Semantic Grounding (`NLA-M15.16.2.8-PredicateGrounding-v1.0`)

**Track:** CPU-only Edge Architecture & Evaluation (`S2-12M` frozen `12.56M` backbone + frozen `Stage1_v2` base + `PredicateCenteredModel`, `1-core` Pure-NumPy INT8/INT4 runtime)  
**Base Commit:** `062ebca` (`NLA-M15.16.2.7-LongContextEdge-v1.0`)  
**Freeze Manifest:** `M15_16_2_8_FREEZE_MANIFEST.json` (`2026-12-08T18:24:15Z`, SHA-256 locked before `.private_labels/` exposure)  
**Historical Safeguard:** `m15_16_2/data/m15_16_2_heldout_140q.jsonl` remains untouched (`sha256: 0ed79e6e...`).

---

## 1. Executive Summary

Prior to M15.16.2.8, predicate span accuracy was the single largest structural bottleneck across NLA long-context and cross-lingual benchmarks (`Dev120 pred_EM=0.5028`, `Blind160 pred_EM=0.4896`; Phase 1 taxonomy identified `A_SPAN` boundary drift, `C_SENSE` polysemy confusion, `D_ARG` predicate/argument confusion, and `E_XLING` EN/ZH verb-particle splits).

M15.16.2.8 built **`PredGround460`** (`160` train / `80` dev / `120` sealed unseen entities / `100` blind OOD lemmas + cross-lingual; zero text/entity overlap), designed and ablated **`PredicateCenteredModel` (`Cand B–F`, up to `+1,278,938` params)** across **3 seeds (`43, 44, 45`)**, verified **counterfactual compatibility & Adaptive WM role-locked routing**, evaluated **once** on frozen `PredSealed120` & `PredBlind100`, and delivered a **zero-PyTorch Pure-NumPy INT8/INT4 edge runtime** running well inside a **`1-core 256 MB prlimit` (`VmHWM = 65.0–65.7 MB`)** with **`1.0000` (`INT8`) / `0.9875–0.9917` (`INT4`) PyTorch parity**.

---

## 2. Headline Results (3-Seed Mean `43, 44, 45`)

### 2.1 `PredDev80` Architecture Ablation (`phase3_arch_candidates.json`)

| Candidate | Added Params | Pred EM | Pred F1 | Frame EM | Frame F1 | Action Acc | Sense Acc | Schema Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CandA_ZeroShot_Stage1v2` | 0 | 0.5250 | 0.7204 | 0.0458 | 0.6921 | — | — | — |
| `CandA_Finetuned_Stage1v2` | 0 | 0.9625 | 0.9781 | 0.2208 | 0.8478 | — | — | — |
| `B_pred_biaffine` | 467,656 | 0.9375 | 0.9733 | 0.1250 | 0.7553 | — | — | — |
| `C_pred_semantic` | 622,175 | 0.9042 | 0.9554 | 0.1208 | 0.7509 | 0.9458 | 0.9292 | 0.9500 |
| `D_joint_pred_arg` | 986,116 | 0.9417 | 0.9699 | 0.1583 | 0.7992 | **0.9542** | **0.9417** | 0.9292 |
| `E_pred_verifier` | 1,278,938 | 0.9375 | 0.9704 | **0.2000** | **0.8005** | 0.9125 | 0.9167 | 0.9208 |

*Critical Phase 3 Diagnostic:* Removing `label_smoothing=0.05` from `-1e4`-masked `span_mat` cross-entropy eliminated probability leakage onto invalid `(s, e)` cells and immediately restored semantic head learning (`act_acc: 0.2125 -> 0.9625`).

### 2.2 One-Time Frozen `PredSealed120` & `PredBlind100` (`phase5_sealed_and_blind_eval.json`)

| Split | Model | Pred EM | Pred F1 | Frame EM | Frame F1 | Action Acc | Sense Acc | Schema Acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PredSealed120` | `CandA_ZeroShot` | 0.5417 | 0.7140 | 0.0805 | 0.6744 | — | — | — |
| `PredSealed120` | `D_joint_pred_arg` | 0.9167 | 0.9628 | **0.3055** | **0.8072** | **0.9222** | **0.9305** | **0.9167** |
| `PredSealed120` | `E_pred_verifier` | **0.9250** | **0.9683** | 0.2250 | 0.7946 | 0.8917 | 0.8917 | 0.8944 |
| `PredSealed120` | `CandF_Hybrid` | **0.9250** | **0.9687** | 0.2250 | 0.7947 | 0.8917 | 0.8917 | 0.8944 |
| `PredBlind100` | `CandA_ZeroShot` | 0.3933 | 0.6701 | 0.0567 | 0.6522 | — | — | — |
| `PredBlind100` | `E_pred_verifier` | 0.6833 | 0.8245 | 0.1133 | 0.7370 | 0.2967 | 0.2333 | **0.5200** |
| `PredBlind100` | `CandF_Hybrid` | **0.7267** | **0.8630** | **0.1167** | **0.7466** | 0.2967 | 0.2333 | **0.5200** |

*Stratified `PredBlind100` finding:* On unseen entities with in-pool verbs (`n=25`), `CandF` reaches `pred_em=0.9067`, `act_acc=sense_acc=schema_acc=0.8933`. On completely OOD unseen verbs (`n=75`), predicate span extraction generalizes strongly (`0.3933 -> 0.6667 EM`, `0.8319 F1`), whereas closed-set softmax `action/sense` heads drop (`0.0978 / 0.0133`) because `3` actions and `5` senses in `PredBlind100` had zero training examples in `PredTrain160`.

### 2.3 Consistency, Multilingual Parity & Adaptive WM Long-Context (`phase4_consistency_and_wm.json`, `phase5_sealed_and_blind_eval.json`)

- **EN / ZH / Mixed Parity (`PredDev80` 3-seed):** `EN pred_em=0.9928`, `Mixed=0.8889`, `ZH=0.8571`.
- **Polysemy Minimal Pairs (`12` controlled pairs, 3-seed):** `sense_acc=0.8055`, `action_acc=0.6945`.
- **Counterfactual Verifier (`real vs swap/roll`):** `ROC-AUC=0.6943` (`3`-seed mean).
- **Role-Locked Adaptive WM (`LongDev120`, `s44`):** `Stage1_v2 pred_em=0.5500 -> CandE=0.6250 -> CandF=0.6417`, `frame_em=0.2583 -> 0.2833`, preserving `src=0.6500, thm=0.6917, dst=0.7917` (**zero regression**).
- **Focused Long-Context Stress (`s44`):** `1K–4K pred_em: 0.5333 -> 0.7333`, `4K–8K: 0.5000 -> 0.7000`, `16K_stress: 0.0000 -> 0.3750` (`pred_F1: 0.3172 -> 0.5478`), `32K_stress: 0.2500 -> 0.6250` (`pred_F1: 0.5405 -> 0.8022`).

### 2.4 Pure-NumPy INT8/INT4 Edge Runtime (`1-Core prlimit`, `phase6_edge_runtime.json`)

- **Disk Bundles (`CandE s44`):** `INT8 = 17.532 MB`, `INT4 (packed g=64) = 12.542 MB`.
- **Zero-PyTorch `256 MB prlimit` (`cache_dequant=False`):**
  - `INT8` (`Dev80`): **`VmHWM = 65.2 MB`**, `226.8 ms/ex`, `pred_em = 0.9375`, **`PT Agree = 1.0000`**, `act = 0.9375`, `sense = 0.9375`.
  - `INT4` (`Dev80` / `Sealed120`): **`VmHWM = 65.0 / 65.7 MB`**, `215.2 / 217.1 ms/ex`, `pred_em = 0.9250 / 0.9417`, **`PT Agree = 0.9875 / 0.9917`**.
- **Zero-PyTorch `512 MB prlimit` (`cache_dequant=True`, `INT8`):**
  - `Dev80` / `Sealed120`: **`VmHWM = 102.8 / 103.8 MB`**, **`58.2 / 57.5 ms/ex`**, `pred_em = 0.9375 / 0.9333`, **`PT Agree = 1.0000`**.

---

## 3. Known Limitations & Next Steps

1. **Zero-shot OOD Verb Action/Sense Generalization:** Closed-set `norm_action_head(16)` and `sense_head(20)` fail on unseen verb classes absent from `PredTrain160`.
2. **Short-to-Long Argument Gap:** `CandE`'s `arg_delta` was trained on short `PredTrain160` sentences and `LongTrain80` `w224` windows; role-locking `s1_base` entity slots `[0..2]` prevents regression, but end-to-end joint `512`-token predicate+argument training is still needed to unlock full `frame_EM` gains on `4K–32K` documents.
3. **See `M15_16_2_9_CPU_RESEARCH_PROPOSAL.md`** for the CPU-only `M15.16.2.9` roadmap directly targeting these gaps.
