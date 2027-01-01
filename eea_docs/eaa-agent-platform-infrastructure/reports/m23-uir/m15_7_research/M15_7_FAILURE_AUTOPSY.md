# M15.7.1 Failure Autopsy Report (`M15_7_FAILURE_AUTOPSY.md`)

**Sprint Date (UTC):** `2026-12-04`  
**Branch:** `arena/ae3c428d-eea` (base `main` `4914298530fec8de768ae5bea1fa45182cf7b578`)  
**Status:** **`BLOCKED` for Original N5 Trace Autopsy (`PARTIAL` on Surviving Structural & Deterministic-Inventory Evidence)**

---

## 1. Honest Execution & Provenance Gate

Per the M15.7 Recovery & Research Sprint constraints:
1. Original **M15.7 Cycle 3 N5 checkpoints** (`cycle3_N5_seed43.pt`, `cycle3_N5_seed17.pt`, `cycle3_N5_seed101.pt`), planner/eval source (`m15_7_planner_model.py`, `m15_7_train_eval.py`, `eval_m15_7_final.py`), frozen blind benchmark (`m15_7_blind_250q.jsonl`, historical prefix `d7c4c048...`), and `final_m15_7_eval.json` are **`MISSING`** from disk, git history/reflog, and GitHub Releases (`gh release list` shows only `m14-stage2-kaggle-14m`).
2. `training/.venv` (`torch`) is also **`MISSING`**.
3. We did **not** train a replacement N5 model, did **not** fabricate N5 traces, and did **not** treat pre-freeze draft benchmarks (`draft_blind_250q_annotations.jsonl`) as the frozen `Blind 250Q`.

Therefore:
- **Inspecting `>=40` failed and `>=20` successful original N5 predictions across all 12 failure dimensions is `BLOCKED`.**
- **All empirical measurements reported in Section 2 & 3 below come exclusively from authentic surviving assets on disk** (`m15_6_train.jsonl`, `m15_6_corpus_dev.jsonl`, `m15_5_blind_120q_annotations.jsonl`, `m15_7_schema.py`, `m15_7_validator.py`, `m15_4_goal_inventory.py`, `stage0_generalization_audit.json`, and the pre-freeze `build_m15_7_benchmarks.py` draft labeled `DRAFT_NOT_FROZEN`).
- Historical N5 category scores (`seed43 = 48/250 = 19.20%`, etc.) are cited strictly in Section 4 as **unverified historical context** (cannot be re-run without the missing `.pt` and `.py` files).

---

## 2. Empirical Structural & Distribution-Shift Evidence from Surviving Assets

Running `python3 eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_7_research/run_surviving_baseline_diagnostics.py` produced `reports/m23-uir/m15_7_research/surviving_empirical_diagnostics.json`:

| Dataset (Provenance Status) | `N` | Valid Schema | Gold Strict Exec | `>=3` Goals | `>=5` Goals | Multi-Output (`>=2`) | `>=2` `@res_*` Edges | `5+` Numbers | Distractor Rate | Entity-ID Digit Collisions | Conditional Rate | Clarify Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `m15_6_train` (`VERIFIED_EXACT`) | 2,952 | 2,952/2,952 | 2,952/2,952 | 16.97% | **0.00%** | 30.01% | 14.53% | 6.00% | 17.28% | 3.25% | **0.00%** | 4.17% |
| `m15_6_corpus_dev` (`VERIFIED_EXACT`) | 651 | 651/651 | 651/651 | 24.12% | **0.00%** | 45.93% | 17.51% | 8.14% | 15.82% | 3.38% | **0.00%** | 7.53% |
| `draft_dev_82q` (`DRAFT_NOT_FROZEN`) | 82 | 82/82 | 82/82 | 37.80% | **8.54%** | 46.34% | 31.71% | 19.51% | 17.07% | 3.66% | **4.88%** | 8.54% |
| `draft_blind_250q` (`DRAFT_NOT_FROZEN`) | 250 | **249/250** | 250/250 | **46.40%** | **10.80%** | 46.00% | **38.80%** | **28.80%** | 15.60% | 2.40% | **5.20%** | 6.00% |

### Key Empirical Structural Gaps Proven Directly on Surviving Data
1. **Severe Goal-Count & Dependency-Depth Out-of-Distribution Jump (`m15_6` vs `draft_blind_250q`):**
   - `>=3` goals jumps **`2.73x`** (`16.97%` -> `46.40%`), and `>=5` goals is **`0.00%`** in `m15_6_{train,corpus_dev}` vs **`10.80%`** in `draft_blind_250q` (with up to `8` goals, `7` `@res_*` edges, and `14` numbers in a single prompt).
   - `>=2` `@res_*` dependency edges jumps **`2.67x`** (`14.53%` -> `38.80%`).
2. **Unseen Operations & Conditional Logic:**
   - Ops present in `draft_blind_250q` but completely absent from `m15_6_train`: **`['MAX_VAL', 'MIN_VAL', 'MOD']`**.
   - Conditional gates (`cond_type != 'NONE'`): **`0.00%`** in `m15_6_{train,corpus_dev}` vs **`5.20%`** in `draft_blind_250q`.
3. **Low Lexical Overlap (`draft_blind_250q` vs `m15_6_train` & `draft_dev_82q`):**
   - Skeleton overlap vs `m15_6_train`: **`0`**.
   - Mean nearest-neighbor 3-gram Jaccard vs `m15_6_train`: **`0.2315`** (`194/250` have `< 0.30`; only `6/250` have `>= 0.50`).
   - Mean nearest-neighbor 3-gram Jaccard vs `draft_dev_82q`: **`0.2568`** (`176/250` have `< 0.30`).
4. **Surviving Deterministic Baseline (`M15.4 GoalInventory`, zero-torch live measurement):**
   - Exact goal-count extraction accuracy collapses as multi-goal composition grows:
     - `m15_5_blind_120q` (`VERIFIED_EXACT`): **`40.83%`** goal-count exact (`100%` `control`, `36%` `sequential`, `28%` `multi_output`, `20%` `multi_entity`).
     - `draft_dev_82q` (`DRAFT_NOT_FROZEN`): **`30.49%`** goal-count exact, `57.32%` output-count exact.
     - `draft_blind_250q` (`DRAFT_NOT_FROZEN`): **`28.40%`** goal-count exact, `56.00%` output-count exact — **`0.00%` (`0/35`) on `three_to_eight_goal`**, **`8.57%` (`3/35`) on `multiple_requested_outputs`**, and **`10.00%` (`3/30`) on `multi_entity_coreference`**.

---

## 3. Forensic Schema & Grounding Bug Found in Surviving Code (`extract_raw_number_spans` + `m157_b_169`)

Inspecting `m15_7_schema.py` and running `m15_7_validator.py` on `draft_blind_250q_annotations.jsonl` uncovered an exact, reproducible structural failure mode:

- **Example `m157_b_169` (`multi_entity_coreference`, `build_m15_7_benchmarks.py:586-589`):**
  - Prompt: `"第 1 组 30 分，第 2 组比它多 20 分，第 3 组是第 2 组减 15 分，组编号不算；输出三组总分及最高组与最低组之差（第 2 组减第 1 组）。"`
  - `extract_raw_number_spans` extracts **9** raw numbers (`indices 0..8`):
    `[(0,'1'), (1,'30'), (2,'2'), (3,'20'), (4,'3'), (5,'2'), (6,'15'), (7,'2'), (8,'1')]`
  - **6 of the 9 extracted numbers (`1, 2, 3, 2, 2, 1`) are entity/group labels (`第 1 组`, `第 2 组`, `第 3 组`), NOT arithmetic operands!**
  - In the surviving pre-freeze draft (`build_m15_7_benchmarks.py`), even the benchmark generator itself miscounted the shifted indices by 1: it emitted `g2: SUB(@res_1, @num_5)` (`2`, the group label!) instead of `@num_6` (`15`), and `distractor_num_indices=[0, 2, 4, 6, 7, 8, 9]` (index `9` is out-of-bounds -> `oob_distractor_idx:9`!).
- **Architectural Implication for Neural Pointer Grounding:**
  - Any neural planner whose pointer head indexes raw digit spans (`@num_0..@num_15`) without explicit **label-vs-operand role classification before step 1** faces severe pointer-index shifts whenever entity labels (`第 k 组`, `Server k`, `Box k`, `Turn k`, `[k]`) appear in the prompt. Across `draft_blind_250q`, prompts contain up to **`14` raw numbers** and distractor items average **`2.05` distractors per item**.

---

## 4. Historical Unverified Context (`Cycle 3 N5` — Missing Checkpoints & Traces)

Historical session records (not independently reproducible locally because `cycle3_N5_seed{43,17,101}.pt`, `m15_7_blind_250q.jsonl`, and `final_m15_7_eval.json` are missing) reported:
- `Cycle 3 N5` (`3`-seed mean): `blind_250q` beam `0.1813 ± 0.0092`, greedy `0.1747 ± 0.0083`, `valid_plan = 0.9360 ± 0.0040`, `dev_80q = 0.4292`, `corpus_dev = 0.3758`.
- `seed43` (`48/250 = 19.20%`) historical category breakdown:
  - `single_goal`: `12/20` (`60.0%`)
  - `conditional_ambig`: `11/20` (`55.0%`)
  - `clarify_missing`: `5/10` (`50.0%`)
  - `implicit_informal`: `10/25` (`40.0%`)
  - `multiple_requested_outputs`: `4/35` (`11.4%`)
  - `sequential_multi_goal`: `3/35` (`8.6%`)
  - `three_to_eight_goal`: `2/35` (`5.7%`)
  - `multi_entity_coreference`: `1/30` (`3.3%`)
  - `combined_multi_goal_output`: `0/40` (`0.0%`)

Notice the tight qualitative consistency between the **live surviving structural complexity measurements** (Section 2–3) and the **historical `seed43` failure profile**: the four worst categories (`combined_multi_goal_output`, `multi_entity_coreference`, `three_to_eight_goal`, `sequential_multi_goal`) are precisely those with `>=3` goals, `>=2` `@res_*` edges, multi-output `report_to_user` selection, and entity-ID digit collisions (`@num_*` shifts). However, **exact earliest-step failure attribution across the 12 taxonomy dimensions requires the missing N5 traces and cannot be claimed as verified.**

---

## 5. Top 3 Structural Bottlenecks & Hypotheses for M15.8 (Grounded in Surviving Evidence)

1. **Multi-Goal / Multi-Output Plan-Depth & `report_to_user` Bottleneck** *(supported by `draft_blind_250q` `46.4%` `>=3` goals, `46.0%` multi-output, and `M15.4` `0%` on `three_to_eight_goal` + `8.57%` on `multiple_requested_outputs`)*:
   - *Hypothesis:* Decomposing planning into explicit **(a) clause/entity segmentation + goal-count prediction** before decoding step-by-step operations/arguments, and adding auxiliary `report_to_user` alignment supervision per output clause, will raise `combined_multi_goal_output` and `three_to_eight_goal` substantially more than widening beam search.
2. **Entity-ID vs Operand Grounding Shift (`extract_raw_number_spans`)** *(supported by `m157_b_169` forensic evidence and `14`-number prompts with `2.05` avg distractors)*:
   - *Hypothesis:* Tagging ordinal/label numbers (`第 k 组`, `Server k`, `Box k`, `Turn k`) with explicit `ENTITY_ID` / `DISTRACTOR` slot features (or separating entity-slot tokens from operand tokens in the span encoder) eliminates `@num_k` index-shift failures in `multi_entity_coreference`.
3. **Training-to-Blind Composition & Op Coverage Gap** *(supported by `0%` `>=5` goals in `m15_6_train` vs `10.8%` in `draft_blind_250q`, unseen ops `MAX_VAL/MIN_VAL/MOD`, and `0.2315` mean trigram Jaccard)*:
   - *Hypothesis:* Curriculum balancing on `3..8`-goal compositional DAGs with unseen ops (`MAX_VAL`, `MIN_VAL`, `MOD`) and strict trigram-similarity de-duplication (without `350x15` template memorization) is required before decoding-level search can help.

---

## 6. Minimum Requirements to Unblock Full 60-Trace N5 Failure Autopsy

1. Restore original `cycle3_N5_seed{43,17,101}.pt`, `m15_7_planner_model.py`, `m15_7_train_eval.py`, and frozen `m15_7_blind_250q.jsonl` (`sha256: d7c4c0488ed6...`) or original `final_m15_7_eval.json` with full per-example trace records.
2. Restore Python `torch` runtime (`training/.venv`).
3. Run evaluation enforcing `preserve_m15_7_artifacts.py --verify-trace-json` so all `250` per-example traces (`pred_plan`, `gold_plan`, `raw_nums`, `predicted_outputs`, `expected_outputs`, `latency_ms`) are retained and classified across all 12 dimensions.
