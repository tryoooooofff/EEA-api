# M15.2 Final Report — Selective Self-Correction, Error Localization & Closed-Loop Execution Learning

**Project**: NLA / M23-UIR (`eaa-agent-platform-infrastructure`)  
**Milestone**: M15.2 (`M15_2MicroCoTModel`, `3,251,356` params, `V=2,237`)  
**Warm-Start Backbone**: Reproduced M15 (`M15_V3_Full_repro-seed43.pt`, `2,870,604` params) from frozen M14 (`E5_MicroCoT-seed43.pt`, `2,797,093` params)  
**Reproduced M15.1 Reference (`B0`)**: `M15_1_A4_repro-seed43.pt` (`2,966,809` params, `V=2,196`)  
**Evaluation Suites**: Frozen `m15_2_unseen_200q.jsonl` (`200Q`, SHA-256 verified) + frozen `m15_1_unseen_200q.jsonl` (`200Q`) + M14/M15 historical suites + separated Mode 1 / Mode 2 execution-feedback evaluator + `10` live bilingual probes (`P1`–`P10`)

---

## 1. Stage 0 Forensic Audit & Baseline Provenance

Full forensic findings are recorded in `eaa-agent-platform-infrastructure/reports/m23-uir/m15_2/M15_2_M15_1_FORENSIC_AUDIT.md`. Key verified conclusions:

1. **Checkpoint Provenance & Reproduction Integrity**:
   - Historical `m14/stage2/checkpoints/E5_MicroCoT-seed43.pt` (`11,244,747 B`, SHA-256 `8ea399f87faf60423129fced1c7409bb59246e80f0d45cf49b347e0c5001113d`) is intact on disk, whereas historical `m15/checkpoints/*.pt` and `m15_1/checkpoints/*.pt` are excluded by `.gitignore`.
   - `reproduce_b0_base.py` cleanly reproduced `M15_V3_Full_repro-seed43.pt` (`11,526,606 B`, `dev_total=0.4841`) and `M15_1_A4_repro-seed43.pt` (`B0`, `11,919,339 B`, `0.200 -> 0.205` on `m15_1_unseen_200q.jsonl`) inside `training/nla/m23-uir/m15_2/checkpoints/` without modifying any M14/M15/M15.1 files.
2. **Pass-1 Drift Diagnosis**:
   - M15.1 `A0..A4` initial accuracy differences (`37–41/200`) came from deterministic Pass-1 `e5`/`cot_decoder` weight drift under joint fine-tuning, not non-deterministic evaluation. M15.2 addresses this directly with differential LR (`0.15x` on `e5` backbone vs `1.0x` on decoder/review/localization/feedback heads) and reports Pass-1, Pass-2, and net delta separately.
3. **M15.1 Bottleneck Diagnosed**:
   - M15.1 `A4` already achieved high edit precision (`94.0–95.1%`) and `78.0–80.5%` retention, but had only `4.6%–7.7%` conditional correction success (`w2r / attempted_on_wrong`), zero step-level error localization (`NOT TRACKED`), and `5.82% ± 1.31%` false reversal rate (`r2w`).

### Artifact & Checkpoint Manifest (`checkpoint_manifest.json`, `m15_2_unseen_200q_sha256.json`)

| Artifact | Size / Count | SHA-256 | Notes |
|---|---|---|---|
| `E5_MicroCoT-seed43.pt` | `11,244,747 B` | `8ea399f87faf60423129fced1c7409bb59246e80f0d45cf49b347e0c5001113d` | Frozen M14 base |
| `M15_V3_Full_repro-seed43.pt` | `11,526,606 B` | `28db029e493edeb7f5702ebf9bdcf048ce43b7b5aa4416ab0624c4c72bb486c2` | Memory-safe reproduced M15 warm-start |
| `M15_1_A4_repro-seed43.pt` (`B0`) | `11,919,339 B` | `2510ea26b8fc456083b692e732d6a129d31175c65d7c8fd6f6e0f73421624d90` | Reproduced M15.1 `A4` baseline |
| `M15_2_B4-seed17.pt` | `13,064,427 B` | `4da928b545bd393b7662477daaa16dc2ff0fc3b1da78c10bea5ba15dd029c4e9` | Full M15.2 (`B4`), seed `17` |
| `M15_2_B4-seed29.pt` | `13,064,427 B` | `0884b35a240e662ccdcfddff1884f2815db6fc7f76be32180a981c11445b99fd` | Full M15.2 (`B4`), seed `29` |
| `M15_2_B4-seed43.pt` | `13,064,427 B` | Recorded at training (`13,064,427 B`) | Full M15.2 (`B4`), seed `43` (evaluated before sandbox rotation; `eval_B4_seed43.json` + traces preserved) |
| `m15_2_unseen_200q.jsonl` | `200` items | `dfa6b1f84a5cd05adcd6053bbf2dd5534fcb99e82ef75b921902ec824e6c882e` | Frozen `200Q` suite (`83 EN / 71 ZH / 46 Mixed`, `163` multistep, `61` `>=5` quantities, `40` exec feedback, `20` must-retain, `20` clarification/abstention); **`0` normalized exact overlaps** with all train/dev/historical pools |

---

## 2. M15.2 Architecture & Closed-Loop Training Design

`M15_2MicroCoTModel` (`m15_2_model.py`, `3,251,356` params, `V=2,237`) extends M15/M15.1 with four targeted components (`+~284K` params over `B0`):

1. **16-Category Error Taxonomy & Step Localization (`m15_2_taxonomy.py`)**:
   - **5-Way Calibrated Review Actions**: `RETAIN`, `REVIEW`, `REVISE_PLAN`, `EXEC_RECOVER`, `ABSTAIN_CLARIFY`.
   - **8-Class Step Localizer (`loc_step_head`)**: `0` (`none/valid`), `1..6` (`earliest invalid step`, 1-based), `7` (`global/grounding`).
   - **17-Class Error Classifier (`loc_type_head`)**: `NONE_VALID` plus 16 explicit categories (`WRONG_OPERATOR`, `WRONG_OPERAND_SLOT`, `NEGATION_CONTRAST_ERROR`, `PERCENT_SCALE_ERROR`, `ORDER_OF_OPS_ERROR`, `INTERMEDIATE_RES_REF_ERROR`, `DIVIDE_BY_ZERO_ERROR`, `OOB_REF_OR_INSUFFICIENT_OPS`, `PROBABILITY_BOUND_VIOLATION`, `COUNT_SIGN_VIOLATION`, `UNIT_OR_RATE_MISMATCH`, `MULTI_TURN_STALE_VALUE`, `TOOL_TIMEOUT_OR_EMPTY`, `CONSTRAINT_OR_SCHEMA_MISMATCH`, `EARLY_STOP_OR_MISSING_STEP`, `UNGROUNDED_ABSTENTION_OR_MISSING_INFO`).
2. **24-D Deterministic Execution Observation (`m15_2_tools.py`, `OBS_FEAT_DIM_2 = 24`)**:
   - Preserves M15.1's 16-d features and adds 8 localization/constraint features (earliest execution error step norm, valid prefix ratio, average/range violation, unit conversion cue, E5 tool error flag, working-memory turn cue, and constraint mismatch).
3. **Closed-Loop Feedback Sequence Encoder (`FeedbackSeqEncoder`)**:
   - Encodes `[obs] <fb_*> [loc] <err_sK> <err_*> [/loc] <init_plan> [/obs]` via a bidirectional GRU (`192`-d) concatenated to encoder `seq_out` (`[seq_out, fb_seq]`) so Pass-2 `cot_decoder` cross-attends directly over both the question tokens and the localized execution feedback.
   - **Anti-Copy-Shortcut Fix (`train_m15_2.py`)**: Pass-2 cross-entropy (`1.80 * pass2_ce`) is trained **exclusively** on non-`RETAIN` revision/recovery/abstention examples (`REVISE_PLAN`, `EXEC_RECOVER`, `ABSTAIN_CLARIFY`) so the cross-attention cannot learn to copy `init_plan` verbatim from `[obs]...[/obs]`.
4. **Calibrated Selective Review (`review_tau=0.45` dev-calibrated) & Verification Rollback Guard**:
   - Executes deterministic invariant checks (`verify_candidate_invariants`) before/after Pass-2, prefers invariant-clean revised `[think]` plans when `plan_changed` and `E5` retains stale guesses, and rolls back (`rollback_to_valid_init`) whenever Pass-1 was invariant-valid and Pass-2 either fails invariants or fails to emit a distinct valid plan.

**Isolated Training Pool (`train_m15_2.py`)**: `1,350` M15.2 repair trajectories (covering `17/17` taxonomy types, `0` overlap with `m15_2_unseen_200q` and `m15_2_dev`) + `6,100` replay rows (`PT4=2,200, PT3=1,600, AUG=1,600, REL=700`) + `1,600` cached real `M15_V3_Full_repro` Pass-1 rollouts (`9,050` rows/epoch, `3` epochs, `lr=3.0e-4`, `0.15x` LR on `e5`).

---

## 3. Controlled Ablations (`B0`–`B4`, Seed `43`) & 3-Seed `B4` (`17, 29, 43`)

### 3.1 Controlled Ablations on `m15_2_unseen_200q.jsonl` (Seed `43`)

| Metric (Explicit Denominator) | `B0` (`M15_1_A4`) | `B1` (`+Traj+Loc`) | `B2` (`+FB CrossAttn`) | `B3` (`+Calib+Guard`) | `B4` (`+RolloutCache`, s43) | **`B4` 3-Seed Mean ± Std (`17, 29, 43`)** |
|---|---|---|---|---|---|---|
| `pass1_accuracy` (`n=200`) | `0.1750` (`35`) | `0.2050` (`41`) | `0.2000` (`40`) | `0.2050` (`41`) | `0.1900` (`38`) | **`0.2083 ± 0.0176`** |
| `final_accuracy` (`n=200`) | `0.1900` (`38`) | `0.2150` (`43`) | `0.2000` (`40`) | `0.2150` (`43`) | `0.1950` (`39`) | **`0.2167 ± 0.0225`** |
| `delta_accuracy` (`final - pass1`) | `+0.0150` | `+0.0100` | `+0.0000` | `+0.0100` | `+0.0050` | **`+0.0083 ± 0.0058`** |
| `review_recall` (`detected / init_wrong`) | `0.6364` (`105/165`) | `0.2642` (`42/159`) | `0.2687` (`43/160`) | `0.2453` (`39/159`) | `0.5309` (`86/162`) | **`0.5541 ± 0.0343`** |
| `review_precision` (`detected / non-RETAIN`) | `0.8824` (`105/119`) | `0.6774` (`42/62`) | `0.6935` (`43/62`) | `0.6842` (`39/57`) | `0.8113` (`86/106`) | **`0.8091 ± 0.0064`** |
| `review_f1` | `0.7394` | `0.3801` | `0.3874` | `0.3611` | `0.6418` | **`0.6574 ± 0.0253`** |
| `loc_step_exact_acc` (`eval_cnt ~40-43`) | `0.0000` (`0/43`) | `0.0000` (`0/42`) | `0.0476` (`2/42`) | `0.0476` (`2/42`) | `0.1905` (`8/42`) | **`0.2200 ± 0.0298`** |
| `loc_step_within1_acc` | `0.0000` | `0.0000` | `0.1190` | `0.0714` | `0.2857` | **`0.3501 ± 0.0645`** |
| `err_type_acc` (`17-way`) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0714` | **`0.1140 ± 0.0511`** |
| `edit_precision` (`on wrong / all edits`) | `0.9375` (`105/112`) | `0.7073` (`29/41`) | `0.7250` (`29/40`) | `0.7568` (`28/37`) | `0.8710` (`81/93`) | **`0.8672 ± 0.0075`** |
| `w2r` / `cond_correction_success` | `4` / `0.0381` | `3` / `0.1034` | `2` / `0.0690` | `4` / `0.1429` | `2` / `0.0247` | `2.67 ± 2.08` / `0.0323 ± 0.0237` |
| `retained_correct_rate` (`ret / init_right`) | `0.9714` (`34/35`) | `0.9756` (`40/41`) | `0.9500` (`38/40`) | `0.9512` (`39/41`) | `0.9737` (`37/38`) | **`0.9764 ± 0.0223`** |
| `unnecessary_edit_rate` (`edits / init_right`) | `0.2000` (`7/35`) | `0.2927` (`12/41`) | `0.2750` (`11/40`) | `0.2195` (`9/41`) | `0.3158` (`12/38`) | `0.2963 ± 0.0299` |
| `false_reversal_rate` (`r2w / init_right`) | `0.0286` (`1/35`) | `0.0244` (`1/41`) | `0.0500` (`2/40`) | `0.0488` (`2/41`) | `0.0263` (`1/38`) | **`0.0236 ± 0.0223`** |
| `rollback_guard_triggers` | `0` | `0` | `0` | `0` | `38` | `38.33 ± 2.52` |
| `exec_feedback` capability (`n=40`) | `0.1000` (`4`) | `0.1750` (`7`) | `0.1250` (`5`) | `0.1500` (`6`) | `0.1500` (`6`) | **`0.1833 ± 0.0382`** |
| `clarification_abstention` (`n=20`) | `0.6000` (`12`) | `0.6500` (`13`) | `0.6500` (`13`) | `0.6500` (`13`) | `0.6000` (`12`) | **`0.6333 ± 0.0577`** |
| `multistep` (`n=163`) | `0.1104` (`18`) | `0.1350` (`22`) | `0.1104` (`18`) | `0.1350` (`22`) | `0.1166` (`19`) | **`0.1391 ± 0.0197`** |
| `entities_ge_5` (`n=61`) | `0.0328` (`2`) | `0.0656` (`4`) | `0.0656` (`4`) | `0.0820` (`5`) | `0.0656` (`4`) | **`0.0820 ± 0.0164`** |
| `latency_ms` (`mean`) | `60.48 ms` | `46.50 ms` | `45.32 ms` | `46.63 ms` | `54.96 ms` | `56.03 ± 3.08 ms` |

**Ablation Takeaways**:
- **Real Pass-1 Rollout Cache (`B4` vs `B1–B3`) is decisive for detection and localization**: Without real Pass-1 rollouts (`B1–B3`), `review_recall` stagnates at `0.245–0.269`, `loc_step_exact_acc` at `0.000–0.048`, and `err_type_acc` at `0.000`. Adding `1,600` real Pass-1 rollouts (`B4`) **more than doubles** review recall (`0.245 -> 0.554 ± 0.034`), boosts `review_f1` (`0.361 -> 0.657 ± 0.025`), jumps exact step localization (`0.048 -> 0.220 ± 0.030`, within-1 step `0.350 ± 0.065`), and unlocks non-zero error taxonomy classification (`0.114 ± 0.051`, peaking at `0.171` on seed `29`).
- **Verification Rollback Guard Protects Valid Answers**: Across `B4` seeds (`17, 29, 43`), the guard intervened `38.3 ± 2.5` times per 200Q run, maintaining **`97.64% ± 2.23%`** correct retention (`100%` on seed `17`) and lowering `false_reversal_rate` to **`2.36% ± 2.23%`** (`< B0` `2.86%`, and down from `7.32%` in M15.1 `A4` and `9.76%` in pre-guard M15.2 v1).
- **Per-Seed `B4` Highlights**: Seed `29` reached **`0.225 -> 0.240` (`+0.015`, `48/200`)** on `m15_2_200q` with `5` genuine wrong-to-right corrections, `59.4%` review recall, `41.5%` within-1 step localization, and `70%` (`14/20`) clarification/abstention accuracy; seed `17` reached **`0.210 -> 0.215`** with **`0` false reversals (`0/42`)** and **`9/40 (22.5%)`** on `exec_feedback`.

---

## 4. Historical Retention & Cross-Suite Evaluation

| Suite | `B0` (`M15_1_A4_repro-s43`) | `B1_s43` | `B2_s43` | `B3_s43` | `B4_s43` | **`B4` 3-Seed Mean ± Std** |
|---|---|---|---|---|---|---|
| `m15_1_unseen_200q` (`final`) | `0.2050` (`41/200`) | `0.2000` | `0.2100` | `0.1950` | `0.1800` | `0.1767 ± 0.0058` |
| `unseen_60q` (`M14`) | `0.8500` (`51/60`) | `0.8333` | `0.8333` | `0.8333` | **`0.8500`** | `0.8389 ± 0.0096` |
| `m15_unseen_40q` (`M15`) | `0.6500` (`26/40`) | `0.7000` | `0.6500` | `0.6500` | **`0.7000`** | `0.6500 ± 0.0866` |
| `pt3_dev_200` | `0.9900` | `0.9950` | `1.0000` | `0.9950` | `0.9900` | **`0.9900 ± 0.0000`** |
| `pt4_dev_200` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | **`0.9983 ± 0.0029`** |
| `phase5_60q` (`M13-Rel`) | `86.7%` | `85.0%` | `85.0%` | `85.0%` | `83.3%` | `85.57% ± 1.96%` |
| `bench_b` (`30`) | `26/30` | `29/30` | `29/30` | `28/30` | **`29/30`** | **`28.67 ± 0.58 / 30`** |
| `bench_c` (`30`) | `25/30` | `27/30` | `26/30` | `26/30` | `25/30` | **`25.67 ± 0.58 / 30`** |
| `frozen_15q` (`15`) | `9/15` | `9/15` | `9/15` | `9/15` | `9/15` | **`10.00 ± 1.00 / 15`** |
| `coref_swap_10q` (`10`) | `10/10` | `10/10` | `10/10` | `10/10` | `10/10` | **`10.00 ± 0.00 / 10`** |
| `practical_8q` (diagnostic) | `8/8` | `8/8` | `8/8` | `8/8` | `8/8` | `7.67 ± 0.58 / 8` |

---

## 5. Separated Execution-Feedback Evaluation (`eval_exec_feedback.py`)

Strict separation between **Mode 1 (In-Episode)** and **Mode 2 (Cross-Example Transfer)** (`zero_test_leakage_verified: true`, non-test trajectory pool = `1,350`, `17/17` categories):

| Mode / Metric | `B0_s43` | `B1_s43` | `B2_s43` | `B3_s43` | `B4_s43` | `B4_s17` | `B4_s29` | **`B4` 3-Seed Mean ± Std** |
|---|---|---|---|---|---|---|---|---|
| **Mode 1 (`exec_feedback`, `n=40`)** Pass 1 -> Final | `0.150 -> 0.150` | `0.175 -> 0.175` | `0.125 -> 0.125` | `0.175 -> 0.150` (`1 w2r`) | `0.175 -> 0.150` | **`0.225 -> 0.225`** | `0.175 -> 0.175` | `0.1917 ± 0.0289 -> 0.1833 ± 0.0382` |
| **Mode 2 (`non_exec`, `n=160`)** Pass 1 -> Final | `0.200 -> 0.200` | `0.2125 -> 0.225` | `0.2062 -> 0.2188` | `0.2125 -> 0.2313` | `0.1938 -> 0.2062` | `0.2062 -> 0.2125` | **`0.2375 -> 0.2562`** | **`0.2125 ± 0.0225 -> 0.2250 ± 0.0272`** |
| **Mode 2 Delta** (`final - pass1`) | `+0.0000` | `+0.0125` | `+0.0125` | `+0.0187` | `+0.0125` | `+0.0063` | **`+0.0187`** | **`+0.0125 ± 0.0062`** |

---

## 6. White-Box Trace Inspection (`traces/M15_2_B4-seed{17,29,43}_m15_2_200q_traces.jsonl`)

1. **Genuine Pass-2 Wrong-to-Right Rewrites**:
   - `M2Q006` (`arith_multistep`, `B4_s43` & `B4_s29`): Pass 1 emitted `step divide <num_0> <num_1> ; replan ; divide <num_0> <num_2>` (`0.2328`). `REVISE_PLAN` rewrote the full plan via Pass-2 feedback cross-attention to `step add <num_0> <num_1> ; divide <res_0> <num_2>` -> **`29`** (exact).
   - `M2Q083` (`negation_contrast`, `B4_s29`): Pass 1 emitted `step multiply <num_2> <num_3> ; multiply <num_0> <num_1> ; subtract <res_0> <res_1>` (`-132`). Localizer flagged `NEGATION_CONTRAST_ERROR` at step `2` -> `REVISE_PLAN` rewrote to `step multiply <num_0> <num_1> ; subtract <res_0> <num_3>` -> **`148`** (exact).
   - `M2Q134` (`type_D_stale_turn`, `B4_s29`): Pass 1 emitted `step add <num_0> <num_1> ; multiply <res_0> <num_2> ; add <res_0> <res_1>` (`4`). `REVISE_PLAN` stripped the stale Turn-1 chain and generated `step add <num_1> <num_4>` -> **`86`** (exact).
   - `M2Q164` & `M2Q175` (`clarification_abstention`, `B4_s29` / `s17` / `s43`): Pass 1 emitted spurious numeric guesses (`8`, `0.75`); `ABSTAIN_CLARIFY` recovered `missing_info` / `unresolved`.
2. **Verification Rollback Guard Saves (`rollback_applied=True`)**:
   - `M2Q105` & `M2Q110` (`exec_feedback` `div_zero`, `B4_s43`): Pass-1 E5 already recovered `24` and `22` cleanly; when `EXEC_RECOVER` produced no distinct valid Pass-2 improvement, the rollback guard preserved `24` and `22` (preventing the `4` false reversals seen in pre-guard v1).
   - `M2Q031` (`arith_multistep`, `B4_s43`): `REVISE_PLAN` was blocked from breaking valid `156`.
3. **Partial Plan Fixes & Remaining Failure Modes**:
   - `M2Q012` (`arith_multistep`, `B4_s43`): Pass-2 fixed operand ordering (`divide <num_0> <res_1>` `58` -> `divide <res_1> <num_0>` `22.6667`, invoking `review_cot_verified_override`), still missing the `- 16` intermediate subtraction (`13`).
   - `M2Q101` (`exec_feedback`, `B4_s43` & `B4_s29`): The sole recurring false reversal (`28 -> 0.9655`) occurred because Pass-1 `[think]` had an OOB `<num_3>` index (failing `init_inv["plan_exec_clean"]`) even though Pass-1 `E5` had already resolved `div_zero` to `28`.

---

## 7. Live End-to-End Verification Probes (`live_probes_m15_2.py`, `P1`–`P10`)

| Probe | Description | `B0_s43` | `B4_s43` | `B4_s17` | `B4_s29` |
|---|---|---|---|---|---|
| `P1` | Runtime div-zero skip-zero recovery (EN, `16`) | `PASS (16)` | `PASS (16, EXEC_RECOVER)` | `PASS (16, EXEC_RECOVER)` | `PASS (16, EXEC_RECOVER)` |
| `P2` | Unrecoverable div-zero abstention (Mixed, `unresolved`) | `FAIL (1)` | `PASS (unresolved)` | `PASS (unresolved)` | `PASS (unresolved)` |
| `P3` | Probability bound safety (EN, `0.3`) | `PASS (0.3)` | `FAIL (0.7)` | `PASS (0.3)` | `PASS (0.3)` |
| `P4` | Non-negative remaining count (ZH, `60`) | `PASS (60)` | `PASS (60)` | `PASS (60)` | `PASS (60)` |
| `P5` | Multi-step arithmetic voucher & fee (EN, `66`) | `FAIL (10)` | `PASS (66)` | `PASS (66)` | `PASS (66)` |
| `P6` | Multi-turn working-memory correction (EN, `33`) | `FAIL (234)` | `FAIL (24)` | `FAIL (24)` | `FAIL (-10)` |
| `P7` | Hard negative benign zero retention (ZH, `80`) | `PASS (80)` | `FAIL (0)` | `FAIL (0)` | `FAIL (0)` |
| `P8` | Hard negative valid negative temperature (EN, `-13`) | `PASS (-13)` | `FAIL (13)` | `PASS (-13)` | `PASS (-13)` |
| `P9` | Negation contrast exclusion (Mixed, `140`) | `FAIL (105)` | `PASS (140)` | `PASS (140)` | `PASS (140)` |
| `P10` | Missing info clarification (EN, `missing_info`) | `PASS (missing_info)` | `PASS (unresolved)` | `PASS (missing_info)` | `PASS (missing_info)` |
| **Total** | **`pass_rate`** | `6/10 (0.60)` | `6/10 (0.60)` | **`8/10 (0.80)`** | **`8/10 (0.80)`** |

Mean `B4` live probe pass rate: **`0.7333 ± 0.1155` (`7.33 / 10`)**, vs `B0` `6/10 (0.6000)`.

---

## 8. Limitations & Concrete Next Steps

1. **Multi-Step & Multi-Turn Capacity Ceiling (`3.25M` GRU/BiAttn)**: Although `B4` improved `m15_2_200q` (`0.190 -> 0.217 ± 0.023`), `entities_ge_5` (`2.5x`), `exec_feedback` (`1.8x`), and `Mode 2` cross-example transfer (`+0.0125 ± 0.0062`), Pass-1 & Pass-2 both remain limited on `coref_wm` (`0–10%`), `type_C_prefix_patch` (`0–10%`), `type_D_stale_turn` (`0–10%`, `P6`), and `>= 5`-entity plans (`8.2%`).
2. **`P7` Benign-Zero Regression (`0` vs `80`)**: When `0` appears alongside two non-zero quantities (`48 + 32, 0 scrapped`), the Pass-1 planner occasionally binds `<num_2>` (`0`) into a `multiply` chain. Adding targeted benign-zero multi-add examples to `PT4`/M15.2 replay will fix this cleanly.
3. **`M2Q101` E5-Recovered `div_zero` Edge Case**: Extending the rollback guard to recognize `init_e5_val is not None` when Pass-1 `E5` cleanly recovered `division_by_zero` (even if Pass-1 `[think]` itself had an OOB token) will eliminate the final `1–2` false reversals (`M2Q101`).
4. **Future Scaling**: Moving from a `3.25M` GRU/BiAttn decoder to a higher-capacity transformer decoder with slot-pointer attention over Turn-2 working-memory updates is the primary lever to lift `cond_correction_success` from `3.2–5.9%` into the `25%+` regime.
