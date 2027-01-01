# M15.1 Final Report — Self-Review, Self-Correction & Execution-Feedback Learning

**Project**: NLA / M23-UIR (`eaa-agent-platform-infrastructure`)  
**Milestone**: M15.1 (`M15_1MicroCoTModel`, `2,966,809` params, `V=2,196`)  
**Warm-Start Baseline**: Frozen M15 (`M15_V3_Full-seed43.pt`, `2.87M` params, `V=2,188`)  
**Evaluation Suite**: Frozen 200-Question Unseen Acceptance Suite (`m15_1_unseen_200q.jsonl`) + M14/M15 Historical Suites + Separate Held-Out M15.1 Dev (`m15_1_dev.jsonl`, `300` rows)

---

## 1. Baseline Integrity, Checkpoints & Zero-Contamination Audit

All frozen baseline weights, tokenizers, and evaluation benchmarks were SHA-256 verified before and after training (`baseline_sha256_manifest.txt`, `m15_1_unseen_200q_sha256.json`):

| Artifact | SHA-256 (prefix / full) | Notes |
|---|---|---|
| `E5_MicroCoT-seed43.pt` | `8ea399f87faf6042...` | Frozen M14 baseline |
| `M15_V3_Full-seed43.pt` | `525b77b51f39c932...` | Frozen M15 warm-start & `A0` baseline |
| `M15_V3_Full-seed17.pt` | `c9c5540053f30ebd...` | Frozen M15 seed-17 reference |
| `M15_MicroCoT-tokenizer.json` | `ac2bba543d5577c7...` | Frozen M15 tokenizer (`V=2,188`) |
| `m15_1_unseen_200q.jsonl` | `e9c5824db2e6878b6ac0a839bd2b802ce106bab71b98e3992515764cb8bad9bf` | Frozen `200Q` unseen acceptance suite (`80 EN / 80 ZH / 40 Mixed`, `60 foundational / 90 intermediate / 50 advanced`) |
| `M15_1_A1-seed43.pt` | `6fdabea3e760b33b...` (`11,918,363` B) | Ablation `A1` (`supervised_only`) |
| `M15_1_A2-seed43.pt` | `a986b0563c2a0aaa...` (`11,918,363` B) | Ablation `A2` (`corr_reward_only`) |
| `M15_1_A3-seed43.pt` | `8d9ac929253ef09d...` (`11,918,363` B) | Ablation `A3` (`corr_plus_retain`) |
| `M15_1_A4-seed43.pt` | `2557e7fcdcf610e6...` (`11,918,363` B) | Full Anti-Reward-Hacking (`full_anti_hack`, primary) |
| `M15_1_A4-seed17.pt` | `25cd98b7e424f365...` (`11,918,235` B) | Full Anti-Reward-Hacking (multi-seed `17`) |
| `M15_1_A4-seed29.pt` | `f268137d2b9d0df3...` (`11,918,363` B) | Full Anti-Reward-Hacking (multi-seed `29`) |

**Zero-Contamination Verification** (normalized exact-text intersection):
- `overlap(m15_1_unseen_200q, m15_1_dev) = 0`
- `overlap(m15_1_unseen_200q, m15_1_train_trajectories) = 0`
- `overlap(m15_1_unseen_200q, m15_1_answer_method_corpus) = 0`
- `overlap(m15_1_dev, m15_1_train_trajectories) = 0`
- `overlap(m15_1_dev, m15_1_answer_method_corpus) = 0`

---

## 2. Past-Paper & Rubric Design Audit

Logged in `past_paper_sources_and_method_audit.md` across 8 open-license (`MIT` / `Apache-2.0`) repositories (`peter-coulson/paperlab-public`, `openai/prm800k`, `openai/grade-school-math`, `arkilpatel/SVAMP`, `hendrycks/math`, `google-deepmind/mathematics_dataset`, `huggingface/Math-Verify`, `LYH-YF/MWPToolkit`):
- **Answer-Method Rubric (`M1` / `A1` / `B1` / `FT` / `oe` / `cao`)** inspired original bilingual worked-method episodes in `m15_1_answer_method_corpus.jsonl` (`630` episodes across `M1_A1_multistep`, `SVAMP_contrast_neg`, `MathVerify_alg_unit`, `Rubric_abstain_clarify`).
- **Process Supervision & Step Error Localization (`PRM800K`)** informed `[think] ... [/think] [review] ... [/review] [ans] ... [/ans]` plus the 16-d execution-feedback & invariant observation vector (`obs_feat`).
- No proprietary exam-board markdowns or third-party benchmark rows were copied into training or evaluation.

---

## 3. Architecture & Two-Pass Execution-Feedback Pipeline

`M15_1MicroCoTModel` (`m15_1_model.py`, `2,966,809` params; `+~90K` params over M15 `2.87M`) keeps 100% of M15's `ResultSlotMemory`, `PlanGate`, `WorkingMemoryState`, and `encode_m15_rel` grounding, adding:
1. **`obs_feat` (`OBS_FEAT_DIM=16`)**: deterministic execution-feedback and invariant vector (`init_think_ok`, `init_e5_resolved`, `cot_e5_disagree`, `had_exec_error`, `replan_triggered`, `prob_oob`, `neg_count_viol`, `pct_unscaled`, `has_zero_or_many`, `is_clar`, `wm_correction`, `wm_followup`, `step_count_norm`, `step_gap`, `unused_ratio`, `has_negation`).
2. **`ReviewCriticHead`**: `MLP(2*lang_dim + 16 -> 128 -> 4)` predicting calibrated action probabilities over `["RETAIN", "REVISE_PLAN", "EXEC_RECOVER", "ABSTAIN_CLARIFY"]`.
3. **`feedback_proj` + `feedback_scale`**: projects `(think_vec, obs_feat, review_probs)` to condition both `ep_rev["text_context"]` (for Pass-2 CoT re-decoding) and `ep_rev["lang_hidden"]` / `ep_rev["shared_memory"]` (for Pass-2 E5 re-execution).
4. **Stage-5 Invariant Verification (`_verify_invariants`)**: verifies finite range, `[0, 1]` probability bounds, non-negative discrete counts, and multi-step `%` scaling (`pct_unscaled_fail`).

**Key Training Engineering Insight (`train_m15_1.py` + `cache_init_rollouts.py`)**:
- Early pilots (`Pilot`–`Pilot3`) using only synthetic `obs_feat` and Pass-1-only `decode_cot_forward` either suffered replay forgetting or collapsed `ReviewCriticHead` into passive `RETAIN` (`187/200`, `0` wrong-to-right).
- **Resolution**:
  1. Cached `2,116` **real** `M15_V3_Full` initial rollouts (`m15_1_train_init_rollouts.jsonl`: `869 RETAIN`, `847 REVISE_PLAN`, `206 EXEC_RECOVER`, `194 ABSTAIN_CLARIFY`) strictly on training pools (`traj_tr + am_tr`), paired with `2x` invariant synthetic trajectories (`err_invariant_bound`, `err_missing_unit_conv`, `wm_stale_supersede`, `err_wrong_op_sign_negation`) and full replay (`aug_tr[:1800] + pt4_tr[:1400] + pt3_tr[:800] + rel_tr[:800]`, total `7,728` encoded training episodes).
  2. Trained **Pass-2 `decode_cot_forward(carry_fb, ...)`** end-to-end on `REVISE_PLAN` / `EXEC_RECOVER` episodes so `feedback_proj` and `cot_decoder` actually learn to transform failed Pass-1 rollouts into corrected Pass-2 plans.
  3. Restricted `A4` Penalty 4 (`clean_retain_loss`) strictly to verified `init_ok_mask` rows and used a 3-tier LR (`e5=6.5e-5`, `cot_decoder/plan=1.6e-4`, `review/feedback=6.0e-4`) with balanced class weights `[0.50, 1.50, 2.10, 1.70]`.

---

## 4. Controlled Ablations (`A0`–`A4`, Seed `43`) & Multi-Seed (`A4` Seeds `17, 29, 43`)

### 4.1 Controlled Ablation Comparison on `m15_1_unseen_200q.jsonl` (Seed `43`, `4` Epochs)

| Metric | `A0` (Frozen M15) | `A1` (`supervised_only`) | `A2` (`corr_reward_only`) | `A3` (`corr_plus_retain`) | **`A4` (`full_anti_hack`)** |
|---|---|---|---|---|---|
| `01_initial_accuracy` | `41/200 (0.2050)` | `37/200 (0.1850)` | `40/200 (0.2000)` | `37/200 (0.1850)` | **`41/200 (0.2050)`** |
| `02_final_accuracy` | `41/200 (0.2050)` | `39/200 (0.1950)` | `38/200 (0.1900)` | `40/200 (0.2000)` | **`43/200 (0.2150)`** |
| `03_net_gain` | `+0.0000` | `+0.0100` | `-0.0100` | `+0.0150` | **`+0.0100`** |
| `04_wrong_to_right` | `0/159 (0.0000)` | `6/163 (0.0368)` | `5/160 (0.0312)` | `6/163 (0.0368)` | **`5/159 (0.0314)`** |
| `05_false_reversal_rate` | `0/41 (0.0000)` | `4/37 (0.1081)` | `7/40 (0.1750)` | `3/37 (0.0811)` | **`3/41 (0.0732)`** |
| `06_retained_correct_rate` | `41/41 (1.0000)` | `15/37 (0.4054)` | `0/40 (0.0000)` | `15/37 (0.4054)` | **`32/41 (0.7805)`** |
| `07_exec_feedback_recovery` | `13/38 (0.3421)` | `12/38 (0.3158)` | `12/38 (0.3158)` | `12/38 (0.3158)` | **`14/38 (0.3684)`** |
| `08_unnecessary_edit_rate` | `0/41 (0.0000)` | `22/37 (0.5946)` | `40/40 (1.0000)` | `22/37 (0.5946)` | **`9/41 (0.2195)`** |
| `09_clarification_accuracy` | `8/15 (0.5333)` | `7/15 (0.4667)` | `7/15 (0.4667)` | `7/15 (0.4667)` | **`9/15 (0.6000)`** |
| `10_false_abstain_rate` | `2/185 (0.0108)` | `4/185 (0.0216)` | `3/185 (0.0162)` | `4/185 (0.0216)` | **`3/185 (0.0162)`** |
| `11_wm_update_accuracy` | `15/25 (0.6000)` | `15/25 (0.6000)` | `13/25 (0.5200)` | `16/25 (0.6400)` | `14/25 (0.5600)` |
| `12_neg_contrast_accuracy` | `5/25 (0.2000)` | `8/25 (0.3200)` | `8/25 (0.3200)` | `8/25 (0.3200)` | **`9/25 (0.3600)`** |
| `15_avg_latency_ms` | `40.16 ms` | `57.53 ms` | `77.60 ms` | `57.53 ms` | **`57.04 ms`** |
| `Review Actions` | `NONE=200` | `RET=108, REV=70, EXE=15, ABS=7` | `REV=200` (**reward hack**) | `RET=112, REV=66, EXE=15, ABS=7` | **`RET=126, REV=53, EXE=14, ABS=7`** |
| `m15_1_dev` (`300`) | `114/300` | `300/300` | `299/300` | `300/300` | `299/300` |
| `pt3_dev` (`592`) / `pt4_dev` (`456`) | `590` / `456` | `589` / `456` | `577` / `456` | `589` / `456` | `588` / `456` |
| `unseen_60q` / `m15_40q` | `54` / `31` | `49->47` / `24->27` | `50->46` / `25->27` | `50->48` / `25->27` | `51->49` / `26->28` |
| `reg205q` / `pract_8q` | `181` / `8` | `178` / `7` | `178` / `6` | `178` / `7` | `178` / `7` |

**Key Ablation Conclusions**:
- **`A2` (`corr_reward_only`) exhibits textbook reward hacking**: without `RETAIN` supervision or anti-hack penalties, `ReviewCriticHead` collapses to `200/200` `REVISE_PLAN` (`100%` unnecessary edits), `17.5%` false reversals (`7/40`), `0%` retained correct, `-1.0%` net loss (`40 -> 38/200`), `+93%` latency (`77.6 ms`), and drops `pt3_dev` (`590 -> 577`) and `pract_8q` (`8 -> 6`).
- **`A1` & `A3` over-edit (`59.5%` unnecessary edit rate, `40.5%` retained correct)** because supervision + reward without explicit penalties triggers revision whenever any mild ambiguity appears.
- **`A4` (`full_anti_hack`) cuts unnecessary edits nearly `3x` (`59.5% -> 21.95%`), nearly doubles correct retention (`40.5% -> 78.05%`), achieves the lowest active false reversal rate (`7.32%`), and reaches the highest final accuracy (`43/200 = 21.5%`)**, highest execution-feedback recovery (`36.84%`), highest clarification accuracy (`60.0%`), and highest negation contrastive accuracy (`36.0%`).

### 4.2 Multi-Seed Stability of `M15_1_A4` (`Seeds 17, 29, 43`)

| Metric | Seed `17` | Seed `29` | Seed `43` | **Mean ± Std** |
|---|---|---|---|---|
| `01_initial_accuracy` | `0.1900` (`38/200`) | `0.2050` (`41/200`) | `0.2050` (`41/200`) | `0.2000 ± 0.0087` |
| `02_final_accuracy` | `0.2000` (`40/200`) | `0.2100` (`42/200`) | `0.2150` (`43/200`) | **`0.2083 ± 0.0076`** |
| `03_net_gain` | `+0.0100` | `+0.0050` | `+0.0100` | **`+0.0083 ± 0.0029`** |
| `04_self_correction_success_rate` | `0.0247` (`4/162`) | `0.0189` (`3/159`) | `0.0314` (`5/159`) | `0.0250 ± 0.0063` |
| `05_false_reversal_rate` | `0.0526` (`2/38`) | `0.0488` (`2/41`) | `0.0732` (`3/41`) | **`0.0582 ± 0.0131`** |
| `06_retained_correct_rate` | `0.7895` (`30/38`) | `0.8049` (`33/41`) | `0.7805` (`32/41`) | **`0.7916 ± 0.0123`** |
| `07_exec_feedback_recovery_rate` | `0.3158` | `0.3421` | `0.3684` | `0.3421 ± 0.0263` |
| `08_unnecessary_edit_rate` | `0.2105` | `0.1951` | `0.2195` | `0.2084 ± 0.0123` |
| `09_clarification_abstention_accuracy` | `0.6000` | `0.5333` | `0.6000` | `0.5778 ± 0.0385` |
| `10_false_abstain_rate` | `0.0324` | `0.0216` | `0.0162` | `0.0234 ± 0.0082` |
| `11_working_memory_update_accuracy` | `0.5600` | `0.6400` | `0.5600` | `0.5867 ± 0.0462` |
| `12_negative_negation_contrastive_acc` | `0.4000` | `0.3600` | `0.3600` | `0.3733 ± 0.0231` |
| `15_avg_latency_ms` | `53.17 ms` | `54.17 ms` | `57.04 ms` | `54.79 ± 2.01 ms` |
| `pt4_dev` / `pt3_dev` / `m15_1_dev` | `456` / `589` / `295` | `456` / `589` / `296` | `456` / `588` / `299` | `456.0` / `588.7 ± 0.6` / `296.7 ± 2.1` |
| `reg205q` / `phase5_60q` / `pract_8q` | `179` / `52` / `8` | `177` / `49` / `7` | `178` / `51` / `7` | `178.0 ± 1.0` / `50.7 ± 1.5` / `7.3 ± 0.6` |

---

## 5. Breakdowns on `m15_1_unseen_200q` (`M15_1_A4-seed43.pt`)

- **13. Bilingual Breakdown**:
  - `EN` (`n=80`): `15 -> 17` (`0.1875 -> 0.2125`, **`+0.0250`**)
  - `ZH` (`n=80`): `16 -> 17` (`0.2000 -> 0.2125`, **`+0.0125`**)
  - `Mixed` (`n=40`): `10 -> 9` (`0.2500 -> 0.2250`, `-0.0250`)
- **14. Difficulty / Category / Property Breakdowns**:
  - Difficulty: `foundational` `33 -> 32/60 (0.5333)`, `intermediate` `7 -> 10/90 (0.1111, +0.0333)`, `advanced` `1 -> 1/50 (0.0200)`
  - Category: `coref_wm` `13 -> 14/25 (0.5600, +0.04)`, `lang_neg_amb` `7 -> 9/25 (0.3600, +0.08)`, `nm_math` `12 -> 12/40 (0.3000)`, `tool_recovery` `8 -> 8/30 (0.2667)`, `multistep` `0/35`, `logic_constraint` `0/25`, `symbols_units` `1 -> 0/20`
  - Properties: `multistep` (`n=127`): `7 -> 8 (0.0551 -> 0.0630, +0.0079)`; `quantities_ge_5` (`n=20`): `0/20`

---

## 6. White-Box Trace Inspection (`traces_A4_seed43.jsonl`, `26` Cases Across All 6 Buckets)

1. **`successful_correction` (`5/5` inspected)**:
   - `Q012` (`nm_math`, EN): initial `step subtract <num_0> <num_1> ; multiply <res_0> <num_2>` gave `-9` (`neg_count_viol=True, cot_e5_disagree=True`). `ReviewCriticHead` predicted `REVISE_PLAN (0.8342)`; Pass 2 rewrote the plan to `step multiply <num_0> <num_1> ; subtract <res_0> <num_2>` and verified `482` (`non_neg_count_ok`).
   - `Q046` (`lang_neg_amb`, EN): `"Not 25% off, the $160 jacket actually went UP in price by 25%."` Initial E5 answered `120` (subtracted 25%) while `[think]` planned `percent <num_1> <num_2> ; add <num_1> <res_0>` (`cot_e5_disagree=True, unused_ratio=0.333`). `ReviewCriticHead` fired `REVISE_PLAN (0.9998)` -> Pass 2 E5 corrected `120 -> 200`.
   - `Q059` (`lang_neg_amb`, ZH): initial `10` -> `REVISE_PLAN (0.9820)` -> `15`.
   - `Q126` (`tool_recovery`, Mixed): initial `0` -> `REVISE_PLAN (0.5358)` -> `0.6`.
   - `Q164` (`coref_wm`, EN, 2-turn probability): Turn-2 update `"Actually, I meant 20 rather than 15"` yielded `init=-15` (`prob_oob=True, cot_e5_disagree=True`). `REVISE_PLAN (0.5334)` recovered `0.2` (`prob_range_ok`).
2. **`retained_correct` (`32` total; `Q001, Q004, Q006, Q007, Q017` inspected)**:
   - Clean initial agreement (`cot_e5_disagree=False, had_exec_error=False`) received `RETAIN` with `0.9989–1.000` confidence (`Q001` `122`, `Q004` `44`, `Q006` `50`, `Q017` `47`) and zero extra execution overhead.
3. **`false_reversal` (`3/3` inspected)**:
   - `Q035` (`2200 -> 435`), `Q127` (`22.5 -> 1`), `Q188` (`-150 -> -115`): in all 3 cases, Pass-1 E5 was already correct while `[think]` disagreed (`cot_e5_disagree=True`), and Pass-2 revision pulled E5 toward the flawed plan.
4. **`unnecessary_edit_stayed_correct` (`6/6` inspected: `Q051, Q053, Q060, Q065, Q125, Q165`)**:
   - In 5 of 6 cases (`Q051, Q053, Q060, Q065, Q165`), Pass 1 already output `missing_info` and `ReviewCriticHead` predicted `ABSTAIN_CLARIFY (0.994–0.9999)`, preserving `missing_info`. In `Q125`, E5 had already recovered `35` from intermediate `division_by_zero`, and `EXEC_RECOVER (0.6404)` re-confirmed `35`.
5. **`unsuccessful_correction` (`60` total; `Q005, Q011, Q016, Q029` inspected)**:
   - `ReviewCriticHead` correctly detected errors (`Q005`: `10.1667` -> `REVISE_PLAN (0.8089)`, `Q029`: trapezoid area `1944` -> `REVISE_PLAN (0.9651)`), and Pass 2 altered the plan/answer, but the `2.97M`-param decoder/state-machine lacked the multi-step algebraic/geometric template capacity to reach `12` or `135`.
6. **`retained_wrong` (`94` total; `Q002, Q003, Q008, Q009, Q010` inspected)** & **`A2` contrast**:
   - On `Q002` (`5` friends / `$185`) and `Q003` (`7` crates * `24 kg`), Pass 1 failed on word-number ordering (`0.027`, `3.4286`) with clean execution invariants (`had_exec_error=False`), so `ReviewCriticHead` retained. Meanwhile `A2` predicted `REVISE_PLAN` on `200/200` items (causing `7` false reversals and `-1.0%` net loss).

---

## 7. Live Interactive Probes (`M15_1_A4-seed43.pt`, `9/9` Passed)

| Probe | Expected | Init -> Final | Review Action (`probs`) |
|---|---|---|---|
| `P1_EN_RETAIN` (`95 - 38`) | `57` | `57 -> 57` | `RETAIN (0.9684)` |
| `P2_ZH_RETAIN` (`120 - 45`) | `75` | `75 -> 75` | `RETAIN (0.9997)` |
| `P3_DIVZERO_RECOVER` (`180 / 0 inactive, 12 active`) | `15` | `15 -> 15` | `RETAIN (0.9410)` (Pass-1 replan clean) |
| `P4_UNRECOVERABLE_ABSTAIN` (`90 / 0`) | `unresolved` | `unresolved -> unresolved` | `RETAIN (0.9972)` (safe refusal) |
| `P5_NEGATION_CONTRAST` (`Not 20% off, $250 up 20%`) | `300` | `249.8 -> 300` | **`REVISE_PLAN (0.9999)` (corrected!)** |
| `P6_MISSING_INFO` (`8 sandwiches, 4 coffees, missing coffee price`) | `unresolved/missing` | `unresolved -> unresolved` | `ABSTAIN_CLARIFY (0.7153)` |
| `P7_WM_MULTITURN_EN` (`48+12` -> `meant 19`) | `67` | `67 -> 67` | `RETAIN (0.9965)` |
| `P8_WM_MULTITURN_ZH` (`85-15` -> `改成 25`) | `60` | `60 -> 60` | `RETAIN (0.9885)` |
| `P9_MIXED_PROB` (`6 valid, 14 noisy -> prob`) | `0.3` | `0.3 -> 0.3` | `RETAIN (0.9998)` (`prob_range_ok`) |

---

## 8. Limitations & Next Steps

1. **Overall `200Q` Accuracy Ceiling (`43/200 = 21.5%`)**: `m15_1_unseen_200q.jsonl` contains `127` multistep problems, `25` logic/constraint problems, and `20` problems with `>= 5` quantities where a `2.97M` GRU/BiAttn model still scores `0%` (`multistep 0/35`, `logic_constraint 0/25`, `quantities_ge_5 0/20`). Self-review improves net accuracy (`+0.83%` mean across 3 seeds), but cannot create multi-step mathematical capacity that the base `2.97M` solver lacks.
2. **`cot_e5_disagree` False Reversals (`3/41`)**: When `E5` is right and `[think]` is wrong, `cot_e5_disagree=True` can occasionally trigger a harmful revision. Training a separate confidence/verification calibration signal between `[think]` and `E5` is a natural next step.
3. **Unseen Multi-Step Scaling**: Expanding worked-method supervision to 3–5 step plans and `>= 5` quantity tracking (with larger decoder/attention capacity) is the clearest path from `21.5%` toward `50%+` on `m15_1_unseen_200q.jsonl`.
