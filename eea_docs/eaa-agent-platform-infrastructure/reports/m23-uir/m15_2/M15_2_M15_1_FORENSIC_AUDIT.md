# M15.2 Stage 0 — Forensic Audit of M15.1 & Official Baselines

**Status**: `VERIFIED`  
**Audit Date**: 2026-11-28 (workspace timestamp)  
**Scope**: Checkpoint & metadata verification (Part 0), initial accuracy inconsistency investigation (Part 1.1), reconstruction of 10 decoupled correction metrics (Part 1.2), and full audit of all 38 `requires_exec_feedback` cases (Part 1.3).

---

## 1. Official Baseline & Checkpoint Preservation Audit (Part 0)

| Artifact | Path | On Disk? | Size / SHA-256 | Metadata / Notes |
|---|---|---|---|---|
| **M14 Official Frozen E5 Baseline** | `training/nla/m23-uir/m14/stage2/checkpoints/E5_MicroCoT-seed43.pt` | **YES** | `11,244,747 B` / `8ea399f87faf60423129fced1c7409bb59246e80f0d45cf49b347e0c5001113d` | `2,797,093` params (`V=2,182`), `dropout=0.15`, `best_epoch=2`, `dev_total=0.4848`, `no optimizer_state_dict` |
| **M15 V3 Full (Seed 43)** | `training/nla/m23-uir/m15/checkpoints/M15_V3_Full-seed43.pt` | **NO** (meta JSON present) | Recorded `525b77b51f39c932354c6030f98cc7bd11a5d615e7bae48ce86e524573b7c3bb` | Excluded by `.gitignore` (`m15/checkpoints/*.pt`) across container snapshot; `M15_V3_Full-seed43-meta.json` confirms `2,870,604` params, `epoch=3`, `best_dev_total=0.4571` |
| **M15.1 A4 (Seed 17)** | `training/nla/m23-uir/m15_1/checkpoints/M15_1_A4-seed17.pt` | **NO** (eval + traces present) | Recorded `25cd98b7e424f365...` (`11,918,235 B`) | Excluded by `.gitignore` (`m15_1/checkpoints/*.pt`) across container snapshot; `eval_A4_seed17.json` & `traces_A4_seed17.jsonl` intact |
| **M15.1 A4 (Seed 29)** | `training/nla/m23-uir/m15_1/checkpoints/M15_1_A4-seed29.pt` | **NO** (eval + traces present) | Recorded `f268137d2b9d0df3...` (`11,918,363 B`) | Excluded by `.gitignore` (`m15_1/checkpoints/*.pt`) across container snapshot; `eval_A4_seed29.json` & `traces_A4_seed29.jsonl` intact |
| **M15.1 A4 (Seed 43)** | `training/nla/m23-uir/m15_1/checkpoints/M15_1_A4-seed43.pt` | **NO** (eval + traces present) | Recorded `2557e7fcdcf610e6...` (`11,918,363 B`) | Excluded by `.gitignore` (`m15_1/checkpoints/*.pt`) across container snapshot; `eval_A4_seed43.json` & `traces_A4_seed43.jsonl` intact |

**Documented Provenance & Protocol Decision**:
- Historical M14/M15/M15.1 artifacts (code, tokenizers, frozen benchmarks, eval JSONs, trace JSONLs, reports) are untouched.
- Because `M15_V3_Full-seed43.pt` and `M15_1_A4-seed{17,29,43}.pt` were gitignored (`*.pt`) and are absent on disk in this sandbox, we **do not** silently substitute `E5_MicroCoT-seed43.pt` as if it were `M15_1_A4`.
- Instead, in `training/nla/m23-uir/m15_2/`, we must either cleanly reproduce the M15 (`seed 43`) -> M15.1 `A4` (`seed 17, 29, 43`) warm-start chain inside `m15_2/checkpoints/` (using the exact frozen scripts and pinned seeds, verifying reproduced `B0` metrics on `m15_1_unseen_200q.jsonl` before running `B1`–`B4`), or explicitly record any differences in the reproduced `B0` starting checkpoint.

---

## 2. Initial Accuracy Inconsistency Investigation (Part 1.1)

Observed `01_initial_correct_count` across M15.1 runs on frozen `m15_1_unseen_200q.jsonl` (`sha256: e9c5824db2e6878b6ac0a839bd2b802ce106bab71b98e3992515764cb8bad9bf`):

| Run | Checkpoint SHA-256 (prefix) | Initial Correct | Final Correct | Exact Pass-1 Match vs `A0` (`both_ok / A0_only / run_only / identical_ans`) |
|---|---|---|---|---|
| `A0` (`M15_V3_Full-seed43`) | `525b77b51f39` | `41/200 (0.205)` | `41/200 (0.205)` | Reference (`41 / 0 / 0 / 200/200`) |
| `A1` (`supervised_only`, s43) | `6fdabea3e760` | `37/200 (0.185)` | `39/200 (0.195)` | `31 / 10 / 6 / 81/200` |
| `A2` (`corr_reward_only`, s43) | `a986b0563c2a` | `40/200 (0.200)` | `38/200 (0.190)` | `34 / 7 / 6 / 85/200` |
| `A3` (`corr_plus_retain`, s43) | `8d9ac929253e` | `37/200 (0.185)` | `40/200 (0.200)` | `31 / 10 / 6 / 81/200` |
| `A4` (`full_anti_hack`, s17) | `25cd98b7e424` | `38/200 (0.190)` | `40/200 (0.200)` | `33 / 8 / 5 / 83/200` |
| `A4` (`full_anti_hack`, s29) | `f268137d2b9d` | `41/200 (0.205)` | `42/200 (0.210)` | `33 / 8 / 8 / 83/200` |
| `A4` (`full_anti_hack`, s43) | `2557e7fcdcf6` | `41/200 (0.205)` | `43/200 (0.215)` | `35 / 6 / 6 / 83/200` |

**Root Cause (Verified from `eval_m15_1.py` and `train_m15_1.py`)**:
1. **Inference was deterministic**: `eval_m15_1.py` calls `model.eval()`, uses `torch.no_grad()` greedy decoding (`logits.argmax`), uses identical `m15_1_unseen_200q.jsonl` (SHA-256 verified), identical turn ordering, and identical `_match_200q` scoring across all runs.
2. **Pass 1 was NOT frozen during M15.1 training**: `train_m15_1.py` updated the shared `e5` encoder/state-machine (`lr=6.5e-5`) and `cot_decoder` (`lr=1.6e-4`) jointly under different ablation review/reward objectives (`A1`–`A4`) and different seeds (`17, 29, 43` controlling batch ordering and `token_dropout=0.05`).
3. **Consequence**: Even though `A0` and `A4-seed43` both reported `41/200` initial accuracy, only `83/200` initial predictions matched verbatim (`35` correct on both, `6` `A0`-only, `6` `A4`-only). Therefore, **initial accuracy differences across M15.1 variants reflect Pass-1 backbone drift during fine-tuning, NOT non-deterministic evaluation**, and M15.2 must report Pass-1 accuracy and Pass-2 correction gain cleanly without conflating them.

---

## 3. Reconstructed Correction Metrics (Part 1.2)

All 10 requested quantities reconstructed directly from `traces_*.jsonl` with explicit denominators:

| Quantity (Exact Definition) | `A0` | `A1_s43` | `A2_s43` | `A3_s43` | `A4_s17` | `A4_s29` | `A4_s43` |
|---|---|---|---|---|---|---|---|
| 1. Total initially incorrect (`init_wrong`) | `159/200` | `163/200` | `160/200` | `163/200` | `162/200` | `159/200` | `159/200` |
| 2. Genuine errors detected (`non-RETAIN` on `init_wrong`) | `0/159` | `70/163` | `160/160` | `66/163` | `59/162` | `65/159` | `65/159` |
| — Review Recall (`detected / init_wrong`) | `0.0000` | `0.4294` | `1.0000` | `0.4049` | `0.3642` | `0.4088` | `0.4088` |
| — Review Precision (`detected / all_non_RETAIN`) | `N/A (0/0)` | `0.7609` (`70/92`) | `0.8000` (`160/200`) | `0.7500` (`66/88`) | `0.8806` (`59/67`) | `0.8904` (`65/73`) | `0.8784` (`65/74`) |
| — Edit Precision (`REVISE/EXEC on init_wrong / all REVISE/EXEC`) | `N/A` | `0.8118` (`69/85`) | `0.8000` (`160/200`) | `0.8025` (`65/81`) | `0.9508` (`58/61`) | `0.9412` (`64/68`) | `0.9403` (`63/67`) |
| 3. Genuine errors correctly localized | `NOT TRACKED` | `NOT TRACKED` | `NOT TRACKED` | `NOT TRACKED` | `NOT TRACKED` | `NOT TRACKED` | `NOT TRACKED` |
| 4. Incorrect cases where correction attempted | `0/159 (0.0%)` | `70/163 (42.9%)` | `160/160 (100%)` | `66/163 (40.5%)` | `59/162 (36.4%)` | `65/159 (40.9%)` | `65/159 (40.9%)` |
| 5. Successful wrong-to-right (`w2r / init_wrong`) | `0/159 (0.0%)` | `6/163 (3.68%)` | `5/160 (3.12%)` | `6/163 (3.68%)` | `4/162 (2.47%)` | `3/159 (1.89%)` | `5/159 (3.14%)` |
| — Conditional success (`w2r / attempted_on_wrong`) | `N/A` | `6/70 (8.57%)` | `5/160 (3.12%)` | `6/66 (9.09%)` | `4/59 (6.78%)` | `3/65 (4.62%)` | `5/65 (7.69%)` |
| 6. Failed corrections (`attempted_on_wrong & not final_ok`) | `0/0` | `64/70` | `155/160` | `60/66` | `55/59` | `62/65` | `60/65` |
| 7. Correct initial answers retained (`retained_correct / init_right`) | `41/41 (100%)` | `15/37 (40.5%)` | `0/40 (0.0%)` | `15/37 (40.5%)` | `30/38 (78.9%)` | `33/41 (80.5%)` | `32/41 (78.0%)` |
| 8. Correct initial unnecessarily touched (`false_rev / init_right`) | `0/41 (0/41)` | `22/37 (4/37)` | `40/40 (7/40)` | `22/37 (3/37)` | `8/38 (2/38)` | `8/41 (2/41)` | `9/41 (3/41)` |
| 9. Incorrect-to-incorrect revisions (`changed_answer`) | `0 (0)` | `64 (35)` | `155 (80)` | `60 (30)` | `55 (38)` | `62 (37)` | `60 (38)` |
| 10. Unresolved cases abstained (`ABSTAIN_CLARIFY` on `init_wrong`) | `0/159` | `1/163` | `0/160` | `1/163` | `1/162` | `1/159` | `2/159` |

**Diagnosis**:
- `A4` already solved detection **precision** (`87.8–89.0%` overall, `94.0–95.1%` on edits) and retention (`78.0–80.5%`).
- The bottleneck is **conditional correction success (`4.6%–7.7%`, `60/65` failed attempts in `A4-seed43`)** plus **missing step-level error localization** (M15.1 had no field identifying *which* step was wrong or *what* caused it).

---

## 4. Audit of All 38 Execution-Feedback Cases (Part 1.3)

Inspecting all 38 items with `requires_exec_feedback == True` in `traces_A0_m15_baseline.jsonl` and `traces_A4_seed43.jsonl`:

- **Overall**: `A0` scored `13/38` (`init=13, final=13`); `A4-seed43` scored `14/38` (`init=13, final=14`).
- **Breakdown of `A4-seed43` on the 38 cases**:
  - **`11` Retained Correct (`init_ok=True, fin_ok=True`)**: `Q101, Q102, Q103, Q104, Q113, Q114, Q157, Q160, Q167, Q175, Q180`. Crucially, `Q102, Q103, Q113, Q114` were Pass-1 built-in E5 `division_by_zero -> replan` successes, NOT Pass-2 feedback recoveries.
  - **`1` Unnecessary Edit Stayed Correct**: `Q125` (Pass 1 already solved `35` via `replan`; `EXEC_RECOVER` re-confirmed `35`).
  - **`1` False Reversal**: `Q127` (Pass 1 got `22.5` right; `[think]` had `cot_e5_disagree=True`, triggering `REVISE_PLAN` which broke `22.5 -> 1`).
  - **`2` Genuine Pass-2 Recoveries (`2/25` Pass-1 errors = `8.0%`)**: `Q126` (`0 -> 0.6`) and `Q164` (`-15 -> 0.2`, `prob_oob=True`).
  - **`10` Undetected Failures (`retained_wrong`)**: `Q107, Q109, Q112, Q115, Q117, Q120, Q121, Q124, Q136, Q176` (`6` of them had `cot_e5_disagree=True` yet `RETAIN` fired!).
  - **`13` Detected-but-Failed Recoveries (`unsuccessful_correction`)**: `Q105, Q106, Q108, Q110, Q111, Q116, Q118, Q119, Q122, Q123, Q129, Q130, Q161`. Key failure modes:
    - **`Q161`**: Pass-1 `[think]` (`step add <num_1> <num_0>`) already equaled `50` (correct), while E5 gave `22` with `insufficient_operands`; `EXEC_RECOVER` fired (`0.4943`) but Pass 2 didn't preserve/use `[think]` over E5's broken execution.
    - **`Q108`**: `oob_res:3` triggered `EXEC_RECOVER (0.9720)`, Pass 2 dropped valid structure and predicted `14` instead of trimmed mean `9.25`.
    - **`Q119`**: `prob_oob=True` (`init=-12.5`) triggered `EXEC_RECOVER (0.9460)`, Pass 2 kept a 4-step wrong plan (`-9.96`) instead of replacing with `divide 9 20 = 0.45`.

**Core M15.2 Mandate Derived from Stage 0**:
1. Add **explicit earliest-step error localization** + **5-way review calibration** (`RETAIN`, `REVIEW`, `REVISE_PLAN`, `EXEC_RECOVER`, `ABSTAIN_CLARIFY`) so the critic does not blindly replace entire plans.
2. Feed **real deterministic tool observations** (actual tool result, error codes, discrepancy, earliest invalid step, preserved valid `<res_k>` slots) into Pass-2 conditioned replanning.
3. Evaluate **selective correction** with calibrated thresholds, hard negatives, and an untouched frozen `m15_2_unseen_200q.jsonl` acceptance set.
