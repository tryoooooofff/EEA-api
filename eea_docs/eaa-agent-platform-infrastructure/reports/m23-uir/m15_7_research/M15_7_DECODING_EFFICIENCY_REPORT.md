# M15.7.2 Decoding Efficiency & Latency Report (`M15_7_DECODING_EFFICIENCY_REPORT.md`)

**Sprint Date (UTC):** `2026-12-04`  
**Branch:** `arena/ae3c428d-eea` (base `main` `4914298530fec8de768ae5bea1fa45182cf7b578`)  
**Status:** **`BLOCKED` (Missing Original N5 Checkpoints, Model/Decode Code, Frozen Dev 80Q, and `torch`)**

---

## 1. Honest Execution & Blocker Statement

The M15.7.2 experiment requires benchmarking the **original frozen M15.7 Cycle 3 N5 checkpoint(s)** on the **original frozen `Dev 80Q` dataset** (`sha256` prefix `52c4708aa41a...`) comparing:
- `Greedy` (`k=1`) vs `Beam k = 2, 3, 4, 6, 8`
- Metrics: exact completion, plan exact match, valid plan rate, goal-count accuracy, output-count accuracy, dependency accuracy, p50/p95 latency, memory overhead, determinism, and distinct valid beam candidates.

### Exact Missing Dependencies Blocking Execution
1. **Checkpoints (`MISSING`):** `cycle3_N5_seed43.pt`, `cycle3_N5_seed17.pt`, `cycle3_N5_seed101.pt` are absent from disk, git history, and GitHub Releases.
2. **Architecture & Decode Code (`MISSING`):** `m15_7_planner_model.py`, `m15_7_train_eval.py`, and `eval_m15_7_final.py` (containing the neural joint-head beam decoder) are absent on disk.
3. **Frozen `Dev 80Q` (`MISSING`):** Frozen `m15_7_dev_80q.jsonl` (`sha256` prefix `52c4708aa41a...`) is absent. The surviving `build_m15_7_benchmarks.py` (`PARTIAL`) emits **`82`** pre-freeze draft items (`sha256: f6080440...`), **not** the frozen `80` items.
4. **Runtime (`MISSING`):** `training/.venv` (`torch`) is absent from the container.

Per sprint rules: we did **not** train a replacement N5 model, did **not** simulate or extrapolate beam `k=2,3,4,6,8` latencies/accuracies, and did **not** benchmark a substitute model on `draft_dev_82q` under the `N5 / Dev 80Q` label.

---

## 2. Historical Context (`NOT REPRODUCED LOCALLY`)

Historical session notes (unverified locally because checkpoints and `final_m15_7_eval.json` are absent) reported:
- **Greedy (`k=1`):** `p50 = 19.99 ms`, `dev_80q = 0.4292` (3-seed mean), `blind_250q = 0.1747 ± 0.0083`
- **Beam (`k=6`):** `p50 = 60.57 ms` (~`3.03x` greedy p50), `dev_80q = 0.4292` (3-seed mean, `+0.0000` vs greedy), `blind_250q = 0.1813 ± 0.0092` (`+0.0066` vs greedy), `valid_plan = 0.9360 ± 0.0040`.
- **Missing historical sweeps:** Beam `k=2, 3, 4, 8`, p95 latency, memory peak, per-beam candidate diversity, and Thinking-mode vs Normal-mode policy recommendation were **never measured** in the surviving artifacts.

---

## 3. Structural Hypothesis & Ready-to-Run Benchmarking Protocol

### Why Greedy vs Beam `k=6` Barely Diverged Historically (`+0.0000` on Dev 80Q, `+0.0066` on Blind 250Q)
Consistent with our surviving empirical structural diagnostics (`surviving_empirical_diagnostics.json`):
- When `valid_plan` is already high (`~0.936`) and the dominant errors occur in **early step decomposition** (goal count `1..8`, `report_to_user` selection, and entity-ID `@num_*` pointer shifts), beam search over step-local joint logits (`log_gc + op_presence`) explores locally valid syntax variations of the **same flawed high-level decomposition**.
- Consequently, we must **not** assume Thinking mode should default to the largest beam (`k=8`): if `k=2` or `k=3` captures the same marginal valid-plan repair at `<1.5–2x` latency, using `k=6` (`3x` latency) or `k=8` (`~4x` latency) wastes compute that is better spent on verifier/repair or architectural multi-goal planning improvements.

### Pre-Built Trace-Retention & Benchmark Verification Gate
To ensure that once `N5` + `Dev 80Q` + `torch` are restored, the decoding sweep preserves full reproducible evidence:
- `preserve_m15_7_artifacts.py --verify-trace-json <path>` enforces per-example trace retention (`id`, `category`, `language`, `question`, `expected_outputs`, `predicted_outputs`, `pred_plan`, `valid_plan`, `latency_ms`) across every beam width `k in {1, 2, 3, 4, 6, 8}`.
- `preserve_m15_7_artifacts.py restore-check` verifies the restored frozen `m15_7_dev_80q_annotations.jsonl` matches historical prefix `52c4708aa41a` before running the sweep.

---

## 4. Minimum Requirements to Unblock M15.7.2

1. Restore original `cycle3_N5_seed{43,17,101}.pt`, `m15_7_planner_model.py`, `m15_7_train_eval.py`, and frozen `m15_7_dev_80q.jsonl` (`52c4708aa41a...`).
2. Restore `training/.venv` with `torch` + `tokenizers`.
3. Run the deterministic `k in {1, 2, 3, 4, 6, 8}` sweep on `Dev 80Q` (`3` warmup runs + timed single-thread CPU inference, measuring p50/p95, RSS delta, exact completion, plan EM, valid plan rate, goal/output/dependency accuracy, determinism across repeated runs, and unique valid plans among top-`k` beams).
