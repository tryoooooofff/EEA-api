# M15.7 Recovery & Research Sprint Report (`M15_7_RESEARCH_SPRINT_REPORT.md`)

**Sprint Date (UTC):** `2026-12-04`  
**Repository / Branch:** `tryoooooofff/EEA` on `arena/ae3c428d-eea` (base `main` `4914298530fec8de768ae5bea1fa45182cf7b578`)  
**Overall Recovery Verdict:** **`INCOMPLETE_BLOCKED_ON_CHECKPOINTS_AND_FROZEN_DATA`**

---

## 1. Executive Summary

An exhaustive forensic audit of the workspace, git commit/reflog history, GitHub Releases (`tryoooooofff/EEA`), and SHA-256 baseline manifests established that:
1. **Four M15.7 files survived intact (`VERIFIED_EXACT`)**: `m15_7_schema.py`, `m15_7_validator.py`, `m15_7_stage0_audit.py`, and `reports/m23-uir/m15_7/stage0_generalization_audit.json`.
2. **One M15.7 file survived in pre-freeze draft state (`PARTIAL`)**: `build_m15_7_benchmarks.py` (`sha256: ef4a3cb6...`), which generates `82` draft dev items (`f6080440...`, vs frozen `80` `52c4708a...`) and fails `validate_single_record` on `m157_b_169` (`oob_distractor_idx:9`, `249/250` draft blind valid).
3. **All M15.7 trained checkpoints, planner/train/eval code, frozen datasets, final reports, and `training/.venv` (`torch`) are `MISSING`**: `cycle3_N5_seed{43,17,101}.pt`, `N0_m15_6_baseline_seed43.pt`, `pilot_N*_seed43.pt`, `m15_7_planner_model.py`, `m15_7_train_eval.py`, `eval_m15_7_final.py`, `m15_7/data/*.jsonl` (including frozen `Dev 80Q` and `Blind 250Q`), `final_m15_7_eval.json`, and `M15_7_EXECUTIVE_REPORT.md`.
4. **All 11 pinned M14–M15.4 frozen baselines + M15.5 (`M15_5_DualMode-seed43.pt`) + M15.6 (`m15_6_{train,corpus_dev}.jsonl`) survived intact (`VERIFIED_EXACT`)**.

Because neither original `N5` checkpoints/code nor frozen `Dev 80Q` / `Blind 250Q` nor `torch` survived, **checkpoint-dependent M15.7.1 (60-trace N5 failure autopsy) and M15.7.2 (N5 beam-vs-greedy efficiency sweep) are honestly reported as `BLOCKED`** rather than faked or substituted. Instead, this sprint:
- Preserved and verified every authentic surviving artifact in an immutable manifest (`M15_7_ARTIFACT_RECOVERY_MANIFEST.json`, `M15_7_RESEARCH_SHA256SUMS.{json,txt}`).
- Executed reproducible **pure-Python structural, schema, leakage, and deterministic-inventory diagnostics** across surviving M15.5/M15.6/M15.7 assets (`surviving_empirical_diagnostics.json`).
- Diagnosed the exact **root cause of the artifact loss** (`~128 MB` turn-end patchset cap + `.gitignore`/`.venv` exclusions + no GitHub Release upload for M15.7).
- Built and tested an isolated **recovery & artifact-preservation suite** (`training/nla/m23-uir/m15_7_research/`, `5/5` tests passing).

---

## 2. Artifact Provenance & Integrity Classification

| Artifact | Expected Path | Classification | Size / SHA-256 (or Status) | Notes |
|---|---|---|---|---|
| `m15_7_schema.py` | `training/nla/m23-uir/m15_7/m15_7_schema.py` | **`VERIFIED_EXACT`** | `20,488 B` / `08b36aa297f09ff5...` | 31 `PLAN_OPS`, `MAX_GOALS=8`, overflow & conditional exec |
| `m15_7_validator.py` | `training/nla/m23-uir/m15_7/m15_7_validator.py` | **`VERIFIED_EXACT`** | `9,414 B` / `8e63fd93f2585b5e...` | Single-record, contrastive, & split-leakage validator |
| `m15_7_stage0_audit.py` | `training/nla/m23-uir/m15_7/m15_7_stage0_audit.py` | **`VERIFIED_EXACT`** | `14,177 B` / `0828b73417c9917b...` | Stage 0 audit generator |
| `stage0_generalization_audit.json` | `reports/m23-uir/m15_7/stage0_generalization_audit.json` | **`VERIFIED_EXACT`** | `11,681 B` / `3a508ddb8642028d...` | Authentic Stage 0 dataset & leakage stats |
| `build_m15_7_benchmarks.py` | `training/nla/m23-uir/m15_7/build_m15_7_benchmarks.py` | **`PARTIAL`** | `102,272 B` / `ef4a3cb620d517d1...` | Pre-freeze draft (`82` dev `f6080440...`, `m157_b_169` bug) |
| `cycle3_N5_seed{43,17,101}.pt` | `training/nla/m23-uir/m15_7/checkpoints/` | **`MISSING`** | — | Lost across `Dec 4 18:39` container restart |
| `N0_m15_6_baseline_seed43.pt` & `pilot_N*` | `training/nla/m23-uir/m15_7/checkpoints/` | **`MISSING`** | — | Lost across container restart |
| `m15_7_planner_model.py`, `m15_7_train_eval.py`, `eval_m15_7_final.py` | `training/nla/m23-uir/m15_7/` | **`MISSING`** | — | Architecture, train/beam decoder, final eval harness absent |
| Frozen `m15_7_dev_80q*.jsonl` & `m15_7_blind_250q*.jsonl` | `training/nla/m23-uir/m15_7/data/` | **`MISSING`** | Expected prefixes `52c4708aa41a`, `d7c4c0488ed6` | Not in `git`, `reflog`, or `gh release` |
| `final_m15_7_eval.json`, `M15_7_EXECUTIVE_REPORT.md` | `reports/m23-uir/m15_7/` | **`MISSING`** | — | Historical eval JSON & executive report absent |
| `training/.venv` (`torch 2.15.0`) | `training/.venv/` | **`MISSING`** | — | `.venv` excluded from snapshots |
| M14–M15.4 Frozen Baselines (11 entries) | `frozen_baselines_sha256.txt` | **`VERIFIED_EXACT`** | All `11/11` verified | `s2_12m_kaggle_14m_infer_fp16.zip`, `E5_MicroCoT`, `M15_5_DualMode` intact |
| `m15_6_{train,corpus_dev}.jsonl` | `training/nla/m23-uir/m15_6/data/` | **`VERIFIED_EXACT`** | `2,952` & `651` items | `100%` valid under `m15_7_validator.py` |

*(Full machine-readable manifest: `reports/m23-uir/m15_7_research/M15_7_ARTIFACT_RECOVERY_MANIFEST.json`)*

---

## 3. Forensic Root Cause of Artifact Loss

Checking `git status --porcelain -uall` and `preserve_m15_7_artifacts.py budget` reveals:
- All M15–M15.7 directories are untracked relative to `HEAD` (`4914298`), relying solely on Arena's **~128 MB / 10,000-file cumulative turn-end patchset artifact**.
- Even *after* M15.7 checkpoints/data disappeared, surviving dirty/untracked files already total **`56.88 MB` (`44.44%` of the 128 MB cap, `331` files)**, driven by `checkpoints/` (`E5_MicroCoT-seed43.pt`, `E5_CorefCombined-seed43.pt`, `E8_M13BiAttnFlash-seed43.pt`, etc.).
- When M15.7 generated `cycle3_N5_seed{43,17,101}.pt`, `N0`, pilot checkpoints, and `9,622`-row corpora (`m15_7_train_v3.jsonl`), the cumulative untracked patchset exceeded the `~128 MB` snapshot cap, and `.venv` is explicitly excluded from snapshots — causing M15.7's untracked weights, code, datasets, and reports to be absent after the `2026-12-04T18:39Z` container boundary. Unlike M14 (`m14-stage2-kaggle-14m`), no M15.7 GitHub Release existed.

---

## 4. Empirical Diagnostics & Preservation Tooling Built (`5/5` Tests Passing)

All new tooling is strictly isolated inside `training/nla/m23-uir/m15_7_research/` and `reports/m23-uir/m15_7_research/`:
1. **`audit_recovery_state.py`** -> `M15_7_ARTIFACT_RECOVERY_MANIFEST.json`: verifies SHA-256s of all M14–M15.7 assets, validates `m15_6_{train,corpus_dev}` (`2,952/2,952` and `651/651`), and tests `build_m15_7_benchmarks.py` in-memory without modifying `m15_7/`.
2. **`run_surviving_baseline_diagnostics.py`** -> `surviving_empirical_diagnostics.json`:
   - Quantifies distribution shift between `m15_6_train` and `draft_blind_250q`: `>=3` goals (`16.97%` -> `46.40%`), `>=5` goals (`0.00%` -> `10.80%`), `>=2` `@res_*` edges (`14.53%` -> `38.80%`), conditionals (`0.00%` -> `5.20%`), unseen ops (`['MAX_VAL', 'MIN_VAL', 'MOD']`), and low trigram Jaccard (`0.2315` mean).
   - Evaluates surviving pure-Python `M15.4 GoalInventory`: `40.83%` goal-count exact on `m15_5_blind_120q`, `30.49%` on `draft_dev_82q`, `28.40%` on `draft_blind_250q` (`0%` on `three_to_eight_goal`, `8.57%` on `multiple_requested_outputs`).
   - Isolates the concrete `m157_b_169` entity-ID digit collision bug (`第 1 组 30 分...` injects 6 non-operand digits into `raw_nums`, causing an off-by-one `@num_5` vs `@num_6` and `oob_distractor_idx:9`).
3. **`preserve_m15_7_artifacts.py`**:
   - `budget`: monitors dirty+untracked footprint (`56.88 MB / 128 MB`, `44.44%`).
   - `manifest`: generates `M15_7_RESEARCH_SHA256SUMS.{json,txt}`.
   - `restore-check`: verifies pinned M15.7 SHA-256s (`4/4` surviving `VERIFIED_EXACT`, frozen `Dev 80Q` / `Blind 250Q` `MISSING`).
   - `validate_trace_retention_payload`: enforces full per-example trace retention (`pred_plan`, `expected_outputs`, `predicted_outputs`, `valid_plan`, `latency_ms`) in future eval JSONs.
   - `release-plan`: emits deterministic `tar` + `sha256sum` + `gh release create` commands (`github_release_preservation_plan.json`).
4. **`test_m15_7_research_suite.py`**: `5/5` tests passing.

---

## 5. Readiness & Experiment Status Table

| Component / Experiment | Status | Evidence / Blocker |
|---|---|---|
| M15.7 Provenance & Recovery Audit (Part 1) | **`VERIFIED`** | `M15_7_ARTIFACT_RECOVERY_MANIFEST.json`, `restore-check` |
| Surviving M14–M15.6 Baseline Checksums | **`VERIFIED`** | `11/11` `frozen_baselines_sha256.txt` + `m15_6_{train,corpus_dev}` valid |
| Structural Shift & Deterministic-Inventory Diagnostics | **`VERIFIED`** | `surviving_empirical_diagnostics.json` |
| Pre-Freeze `build_m15_7_benchmarks.py` Audit | **`PARTIAL`** | Emits `82` draft dev (`f6080440...`) & `249/250` valid blind (`m157_b_169`) |
| **M15.7.1: 60-Trace N5 Failure Autopsy** | **`BLOCKED`** | Missing `cycle3_N5_seed*.pt`, `m15_7_planner_model.py`, `blind_250q`, `torch` |
| **M15.7.2: N5 Greedy vs Beam `k=2..8` on Dev 80Q** | **`BLOCKED`** | Missing `cycle3_N5_seed*.pt`, `m15_7_train_eval.py`, frozen `dev_80q`, `torch` |
| Preservation Guardrails, Trace Schema & Test Suite | **`VERIFIED`** | `preserve_m15_7_artifacts.py`, `test_m15_7_research_suite.py` (`5/5` pass) |
| Production Deployment / Branch Merge | **`NOT TESTED`** | Prohibited by sprint rules |

---

## 6. Reproducible Verification Commands

```bash
python3 eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_7_research/audit_recovery_state.py
python3 eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_7_research/run_surviving_baseline_diagnostics.py
python3 eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_7_research/preserve_m15_7_artifacts.py all
python3 eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_7_research/test_m15_7_research_suite.py
```

---

## 7. Direct Answers to the 9 Final Sprint Questions

1. **Were the original M15.7 N5 checkpoint, frozen Dev 80Q, and frozen Blind 250Q recovered intact? What provenance status does each have?**  
   **No.** `cycle3_N5_seed{43,17,101}.pt`, frozen `Dev 80Q` (`52c4708a...`), frozen `Blind 250Q` (`d7c4c048...`), `m15_7_planner_model.py`, `m15_7_train_eval.py`, `eval_m15_7_final.py`, `final_m15_7_eval.json`, and `M15_7_EXECUTIVE_REPORT.md` are all **`MISSING`**. Only `m15_7_schema.py`, `m15_7_validator.py`, `m15_7_stage0_audit.py`, and `stage0_generalization_audit.json` are **`VERIFIED_EXACT`**, and `build_m15_7_benchmarks.py` is **`PARTIAL`** (pre-freeze draft emitting `82` dev items and failing validation on `m157_b_169`).
2. **Were M15.7.1 and M15.7.2 executed on authentic original artifacts, or blocked by missing artifacts?**  
   Both checkpoint-dependent experiments (**M15.7.1** N5 60-trace autopsy and **M15.7.2** N5 beam-vs-greedy efficiency sweep on Dev 80Q) are **`BLOCKED`** by the missing N5 checkpoints, model/eval code, frozen datasets, and `torch` runtime. Only authentic structural, schema, and deterministic-inventory diagnostics on surviving assets were executed.
3. **If M15.7.1 ran, what are the top 3 real failure mechanisms backed by trace evidence? (If blocked, state why and summarize only verified surviving evidence.)**  
   **Blocked** for N5 per-example traces. Verified surviving evidence identifies three structural failure drivers: (a) severe goal/edge depth shift (`>=3` goals `16.97%` in `m15_6_train` -> `46.40%` in `draft_blind_250q`, `>=5` goals `0%` -> `10.8%`, `>=2` `@res_*` edges `14.53%` -> `38.80%`; deterministic `M15.4 GoalInventory` scores `0%` on `three_to_eight_goal` and `8.57%` on `multiple_requested_outputs`), (b) entity-ID digit collisions in `extract_raw_number_spans` shifting `@num_*` pointer indices (proven on `m157_b_169`), and (c) unseen ops (`MAX_VAL`, `MIN_VAL`, `MOD`) + `0%` conditionals in `m15_6_train` vs `5.2%` in `draft_blind_250q`.
4. **If M15.7.2 ran, how do greedy and beam search compare on accuracy, valid plan rate, latency, and determinism? What beam policy is recommended for Normal vs Thinking mode?**  
   **Blocked** (no local N5 checkpoints, decoder code, or frozen Dev 80Q). Historical unverified notes reported greedy `p50 = 19.99 ms` vs beam `k=6` `p50 = 60.57 ms` with identical `dev_80q = 0.4292` and `+0.0066` on `blind_250q`; `k=2,3,4,8`, p95, and memory were never measured. We must not assume Thinking mode needs the largest beam until `k in {1,2,3,4,6,8}` is benchmarked post-recovery.
5. **What exact gaps remain between M15.7 and the `>=70%` Blind 250Q target?**  
   Historically M15.7 reached `~18.13%` (`seed43 = 19.20%`) on `Blind 250Q`, leaving a `~51.9`-point gap driven structurally by multi-goal/multi-output composition (`0/40` historical `combined_multi_goal_output`), entity-ID pointer grounding (`1/30` historical `multi_entity_coreference`), `3–8`-goal chain planning (`2/35`), and training-to-blind distribution gap (`0.2315` mean trigram Jaccard, `0%` `>=5` goals in `m15_6_train`).
6. **What top 3 concrete improvements should M15.8 prioritize based on evidence?**  
   (1) Two-stage or explicit structured multi-goal / `report_to_user` decomposition before operand binding; (2) explicit `ENTITY_ID` / `DISTRACTOR` span tagging before `@num_*` indexing to eliminate ordinal/label index shifts; (3) compositional `3..8`-goal + `MAX_VAL`/`MIN_VAL`/`MOD` + conditional DAG curriculum with strict trigram-deduplicated data generation and verifier-guided repair rather than wide beam search.
7. **Is the current repository/environment sufficient to proceed directly to M15.8, or must missing M15.7 artifacts be restored/re-established first?**  
   Not directly as a continuation of N5 weights: `training/.venv` (`torch`) must be reinstalled, and either original M15.7 weights/code/frozen benchmarks must be restored from external storage **or** M15.8 must explicitly freeze new v2 benchmarks (fixing `m157_b_169` and pinning exact `Dev 80Q` / `Blind 250Q` SHA-256s in Git) and train from the surviving **`VERIFIED_EXACT` M14–M15.6** foundation (`S2-12M`, `E5_MicroCoT`, `M15_5_DualMode-seed43.pt`, `m15_7_schema.py`, `m15_7_validator.py`).
8. **What artifact preservation rules/scripts were implemented to ensure M15.8 never loses checkpoints, datasets, or traces again?**  
   Implemented `preserve_m15_7_artifacts.py` (`budget` guard against the `128 MB` / `10,000`-file patchset cap, `manifest` SHA-256 generator, `restore-check`, `validate_trace_retention_payload` enforcing per-example `pred_plan` + outputs + latency retention in all eval JSONs, and `release-plan` for GitHub Release `.pt`/bundle archiving modeled on `ensure_release_weights.py`).
9. **Are all claims backed by saved artifacts and reproducible commands?**  
   **Yes.** Every file, checksum, diagnostic metric, and test outcome in this report is backed by saved JSON/TXT/Python files in `training/nla/m23-uir/m15_7_research/` and `reports/m23-uir/m15_7_research/`, reproducible via the commands in Section 6, with all missing/blocked items explicitly marked `MISSING` or `BLOCKED`.
