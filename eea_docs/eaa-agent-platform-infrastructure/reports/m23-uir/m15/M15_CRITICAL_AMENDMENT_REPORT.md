# M15 Critical Amendment — Micro-CoT Direct Architecture, Grounding, Training & Verification Report

## 1. Executive Summary
Following the M14 Stage 2 R3 polish (`E5_MicroCoT-seed43.pt`, `2,797,093` params, `V=2182`, frozen), an end-to-end diagnostic audit revealed that remaining real-world failures did **not** stem merely from insufficient data volume, but from specific architectural, grounding, tokenizer, training-objective, and verification defects across the 10-stage reasoning pipeline (`understand -> extract -> preserve relations -> identify unknowns -> intermediate states -> op selection -> Working Memory -> self-correct -> verify -> respond`).

All M15 work was executed in strict isolation under `training/nla/m23-uir/m15/` and `reports/m23-uir/m15/`, leaving all frozen M14 baselines untouched. With only **+73,511 parameters (+2.6%, total `2,870,604`)**, M15 warm-started from frozen M14 and delivered large, reproducible gains across two seeds (`seed=43`, `seed=17`) on unseen generalization, multi-step intermediate chaining, contrastive minimal pairs, and multi-turn Working Memory:

| Model / Variant | Params | `Unseen 60Q` (Hybrid / `think_plan`) | `M15 Unseen 40Q` (Total / Pairs / MultiStep / GroundSC / WM) | `PT3 Dev (592Q)` | `PT4 Dev` | `205Q E5-Core` | `Pract 8Q` |
|---|---|---|---|---|---|---|---|
| **M14 Frozen Baseline (`E5_MicroCoT-seed43`)** | 2,797,093 | 51/60 (85.0%) / 0/60 | **16/40 (40.0%)** · 2/5 · 0/10 · 5/10 · 5/10 | 589/592 | 135/365 | **185/205** | 7/8 |
| `M15_V3_NoResMem-seed43` (`--no-res-mem`) | 2,855,372 | 52/60 (86.7%) / 43/60 | 31/40 (77.5%) · 4/5 · 6/10 · 8/10 · 8/10 | **590/592** | 430/430 | 181/205 | **8/8** |
| `M15_V3_NoPlanGate-seed43` (`--no-plan-gate`) | 2,814,443 | 53/60 (88.3%) / 43/60 | 31/40 (77.5%) · 4/5 · 4/10 · 9/10 · 9/10 | 589/592 | 456/456 | 182/205 | 7/8 |
| `M15_V3_NoContrast-seed43` (`--no-contrast`) | 2,870,604 | **54/60 (90.0%)** / 42/60 | 30/40 (75.0%) · 4/5 · 5/10 · 9/10 · 8/10 | 589/592 | 448/448 | 184/205 | **8/8** |
| **`M15_V3_Full-seed43`** | 2,870,604 | **54/60 (90.0%) / 44/60** | **31/40 (77.5%) · 4/5 · 6/10 · 8/10 · 9/10** | **590/592** | **438/438** | 181/205 | **8/8** |
| **`M15_V3_Full-seed17` (2nd Seed)** | 2,870,604 | **54/60 (90.0%) / 44/60** | 30/40 (75.0%) · 4/5 · 5/10 · 9/10 · 8/10 | 589/592 | **456/456** | 182/205 | **8/8** |

*(Also notable: `M15_V2_Full-seed43`, which focused 2x weight on PT4 without full `rel_data` replay, reached `34/40 (85.0%)` on `M15 Unseen 40Q` with `7/10` on `multistep_res` and `9/10` on `wm_multiturn`, demonstrating the upper headroom when balancing PT4 vs historical ratio replay.)*

---

## 2. Diagnosed Root Causes in Frozen M14

1. **Grounding Defects (`rel_grounding.py` / `m13_number_grounding.py`)**:
   - `"Three times a number minus 5 equals 22"` (`U25`) triggered `en_neg_prefix_digit`, extracting `-5.0 (negative)` instead of binary subtraction (`+5.0`).
   - Collective Chinese pair phrases (`"两箱水果共重 46..."` in `U30` and `"甲乙两人共有 48 个苹果..."` in Studio live probe) grounded `"两"` as a spurious `2.0` at `slot 0` or `slot 2`, shifting all subsequent operand slots and causing catastrophic division/multiplication errors (`149.3333` vs `27.0`; `1.0417` vs `18.0`).
2. **Intermediate Result Slot Collapse (`build_micro_cot_data.py` & `rel_model.py`)**:
   - `_fmt_ref` collapsed all intermediate references `r >= 8` into a single `"result"` string, producing ambiguous targets such as `subtract result result`.
   - `E5`'s `SpanNumberPointer` only built keys over input tokens (`0..7`); slots `8..13` (`res_0..res_5`) fell back to static bias logits with zero content memory of what operation/operands produced each intermediate value.
3. **Decoupled Planner & Execution (`micro_cot_model.py`)**:
   - `MicroCoTDecoder` was purely passive at inference time: `[think]` did not condition `E5`'s state machine (`ep_state`), and `E5` ignored `[think]` even when `[think]` had already generated an exact symbolic DAG (`U33`, `M12`, `M34`, `M38`).
4. **Weak Polarity Discrimination & Missing Multi-Turn/Replan Supervision**:
   - M14 failed `"涨价 15%"` (`68.0` discount instead of `92.0` markup), `"withdrew $145"` (`665` instead of `375`), `"今天新入库了 65 件"` (`155` instead of `285`), and `divide(X, 0) -> replan` recovery (`U57` returned `-144` / `0` instead of `18`).

---

## 3. Targeted M15 Architectural & Training Amendments

1. **General Grounding Refinements (`m15/m15_grounding.py`)**:
   - Normalizes arithmetic-subject binary `"minus <num>"` to `+num` while preserving genuine unary negatives (`"minus 5 degrees"`, `"= minus 5"`, `"-5"`).
   - Suppresses collective pronoun `"两<clf>"` (`"两箱..."`, `"甲乙两人..."`) when paired with total/comparison cues (`共`, `比`), while preserving explicit multiplicative quantities (`"买两箱苹果每箱 12 个"`).
   - Verified across all 60 `Unseen 60Q` questions: modified **only** `U25` and `U30`.
2. **Indexed Result Tokenizer (`m15/m15_tokenizer.py`, `V=2188`)**:
   - Extends `E5_MicroCoT-tokenizer.json` (`V=2182`) with `<res_0>..<res_5>` (zero `<unk>`), initialized from M14's `"result"` embedding.
3. **Out-of-Place `ResultSlotMemory` & Coupled `think_vec` Conditioning (`m15/m15_model.py`)**:
   - `M15RelBiAttnModel` writes differentiable 64-d keys (`res_key_proj` over `[exec_h, softmax(tool), softmax(op_a), softmax(op_b)]`) into slots `8..13` via out-of-place `torch.where` at each `tool` step so `SpanNumberPointer` attends over both input numbers and prior intermediate results.
   - `M15MicroCoTDecoder` pools `[think]...[/think]` hidden states into `think_vec` and injects it into E5 via `plan_lang_gate` / `plan_mem_gate` (`plan_scale` initialized at `0.25`).
   - `run_m15_micro_cot_turn` raises `max_input_len=512` (fixing long-narrative overflow like `SR43`) and performs Stage 8/9 cross-verification between `E5` execution and `execute_think_plan` (recovering when `E5` returns unresolved, hits `0.0` on a `replan` trace, outputs an out-of-range probability, or stops at a raw rate `< 1` on a multi-step `%` prompt).
4. **Contrastive Minimal-Pair Objective & PT4 Corpus (`m15/m15_data.py`, `m15/train_m15.py`)**:
   - `m15_pt4_{train,dev}.jsonl` (`5,086` train / `468` dev, zero contamination verified against all forbidden pools, `Unseen 60Q`, and `M15 Unseen 40Q`) covers: `m15_contrastive_pairs`, `m15_multistep_res` (11 multi-step DAG families), `m15_replan_recovery`, `m15_verbal_eq`, and `m15_wm_multiturn` (`<turn_sep>` follow-ups & `"still missing / 还是缺"` abstention).
   - Trains jointly with operator/ref-weighted CoT CE (`1.45x` on `<res_k>`, `<num_k>`, operators, `[ans]`) and contrastive cosine margin loss across `pair_group_id` pairs (`contrast_weight=0.35`), replaying full `rel_sym`, `aug_tr`, `pt3_tr`, and `m13` shadow episodes.

---

## 4. Controlled Ablation & Live-Probe Findings

- **Effect of `ResultSlotMemory` (`Full` vs `NoResMem`)**: Removing `ResultSlotMemory` dropped `Unseen 60Q` from `54/60` to `52/60` (`long_multi: 6 -> 5`, `word_eq: 10 -> 9`, `think_plan_exec: 44 -> 43`).
- **Effect of `plan_gate` (`Full` vs `NoPlanGate`)**: Removing `think_vec -> E5` conditioning caused the largest degradation on multi-step reasoning (`long_multi: 6 -> 4`, `multistep_res: 6 -> 4`, `cot_e5_agree: 50 -> 46`, `Pract8Q: 8 -> 7`, `dev_total: 0.4571 -> 0.4727`), proving that coupling CoT planning into the state machine directly aids execution.
- **Effect of Contrastive Loss (`Full` vs `NoContrast`)**: Removing the contrastive pair margin loss lowered `M15 Unseen 40Q` (`31 -> 30`, `multistep_res: 6 -> 5`, `wm_multiturn: 9 -> 8`) and `Unseen 60Q word_eq` (`10 -> 9`), though `NoContrast` retained slightly higher raw `model.e5` legacy `205Q` (`184` vs `181`).
- **Live 9-Probe Verification (`M15_V3_Full-seed43`)**: **`9/9 (100%)`** — passed seashells (`52`), discount (`150`), ratio_diff (`12`), perimeter (`44`), multi-turn (`75`), probability (`0.3`), `kg->g` (`2850`), Chinese collective pair (`"甲乙两人共有 48 个苹果..."` -> `18`), and Chinese markup (`"涨价 15%"` -> `92`), vs M14's `7/9`.

---

## 5. Limitations & Open Directions

1. **Pure Neural `[ans]` Arithmetic**: In a `2.87M`-param GRU, end-to-end numeric calculation inside `[ans]...[/ans]` without tool execution remains `1–2/60`; NLA relies on symbolic `[think]` planning + tool execution + Stage 9 verification.
2. **Legacy `205Q` Raw `model.e5` vs Coupled Inference**: Evaluating `model.e5` alone without `think_vec` yields `181–184/205` vs M14's `185/205`, because `model.e5` adapts to receive `think_vec` conditioning during training.
3. **Hard 4–5 Operand Ordering & Label Grounding**: `U31`, `U36`, `M16`, `M17`, and `M19` (`"Group 1 ... Group 2 ..."`) show that 5-slot long stories and numbered entity labels (`Group 1`) still cause occasional slot shifts in both `[think]` and `E5`.
4. **Artifacts**: Evaluation JSONs for all 6 models reside in `reports/m23-uir/m15/*.json`. Experiment `.pt` checkpoints (`~11.5 MB` each) and regenerable `m15_pt4_*.jsonl` files are git-ignored under `training/nla/m23-uir/m15/` and reproducible from `train_m15.py`.
