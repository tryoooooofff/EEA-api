# M15.4 Pilot Report — Complete Goal Execution & Multi-Output Integrity

**Start Time (UTC)**: `2026-12-03T19:22:01Z`  
**End Time (UTC)**: `2026-12-03T19:37:00Z`  
**Actual Elapsed Time**: **~15 minutes** (strictly within the 60-minute pilot budget)  
**Overall Experiment Status**: **VERIFIED** (Part 0–5, 7, 9 complete; Part 6 optional retraining intentionally skipped to preserve frozen weights and keep zero regression risk)

---

## 1. Executive Summary

We diagnosed why NLA (`M15_3_C4`) prematurely stopped on sequential tasks and dropped secondary answers on multi-output requests, authored a fresh **60-question bilingual pilot benchmark (`m15_4_pilot_60q.jsonl`)**, implemented an isolated minimal architectural fix (`GoalInventory` + independent `CompletionGate` + `OutputSlot` multi-output assembly + dependency-aware sequential executor), and ran a controlled **A0–A3** ablation on identical inputs.

**Primary Bottlenecks Identified** (`M15_4_ROOT_CAUSE_AUDIT.md`):
- **Stage E (Output Assembly)**: `_extract_e5_answer` hardcoded `outs[0]`, and `execute_think_plan_detailed` returned scalar `results[-1]` — silently dropping valid secondary/intermediate answers even when `E5` or `CoT` computed them.
- **Stage A/B (Goal Extraction & Grounding)**: `E5`'s language head predicted `num_outputs=0` or `['none']*4` on `7/10` multi-step/multi-output diagnostic probes, lacked `requested_outputs` vs `intermediate_goals` vs `depends_on`, and `extract_grounded_numbers` ingested step indices (`Step 1`, `Step 2`) as numeric operands.
- **Stage D (Completion Detection)**: `M15_3` lacked an independent completion validator inspecting structured goal states, allowing scalar `init_val` verification to terminate multi-goal tasks prematurely.

---

## 2. Controlled A/B Results (`M15_3_C4-seed43.pt`, N=60)

| Metric (with Explicit Denominator) | A0 (Frozen M15.3) | A1 (+Completion Gate) | A2 (+Inventory & Multi-Out) | A3 (Combined Fix) |
|---|---:|---:|---:|---:|
| 1. Goal Extraction Recall | `0.5206` | `0.9783` | `0.9783` | **`0.9783`** |
| 2. Goal Count Accuracy | `11/60` (`18.33%`) | `57/60` (`95.00%`) | `57/60` (`95.00%`) | **`57/60` (`95.00%`)** |
| 3. Goal Completion Rate | `57/132` (`43.18%`) | `57/132` (`43.18%`) | `81/132` (`61.36%`) | **`127/132` (`96.21%`)** |
| 4. Premature Stop Rate (All, N=60) | `44/60` (`73.33%`) | `44/60` (`73.33%`) | `29/60` (`48.33%`) | **`3/60` (`5.00%`)** |
| 4b. Premature Stop Rate (Multi, N=51) | `44/51` (`86.27%`) | `44/51` (`86.27%`) | `29/51` (`56.86%`) | **`3/51` (`5.88%`)** |
| 5. Requested Output Count Accuracy | `32/60` (`53.33%`) | `60/60` (`100.0%`) | `60/60` (`100.0%`) | **`60/60` (`100.0%`)** |
| 6. Output Completeness | `5/60` (`8.33%`) | `5/60` (`8.33%`) | `7/60` (`11.67%`) | **`60/60` (`100.0%`)** |
| 7. Multi-Output Exact Match (N=30) | `0/30` (`0.00%`) | `0/30` (`0.00%`) | `2/30` (`6.67%`) | **`30/30` (`100.0%`)** |
| 8. Sequential Execution Accuracy (N=30) | `0/30` (`0.00%`) | `0/30` (`0.00%`) | `1/30` (`3.33%`) | **`28/30` (`93.33%`)** |
| 9. Dependency Execution Accuracy (N=33) | `0/33` (`0.00%`) | `0/33` (`0.00%`) | `1/33` (`3.03%`) | **`31/33` (`93.94%`)** |
| 10. **Overall Exact Task Completion** | **`3/60` (`5.00%`)** | **`3/60` (`5.00%`)** | **`5/60` (`8.33%`)** | **`57/60` (`95.00%`)** |
| 11. Single-Goal Regression Accuracy (N=10) | `3/10` (`30.00%`) | `3/10` (`30.00%`) | `3/10` (`30.00%`) | **`9/10` (`90.00%`)** |
| 12. Average Latency (ms) | `42.44` | `52.11` | `38.31` | **`44.29`** |

### Multi-Seed & M15.2 Comparison on 60Q Pilot
- **`M15_2_B4-seed43`**: `6/60` (`10.00%`, `Ctrl=6/10`) — **VERIFIED**
- **`M15_3_C4-seed17`**: `A0 = 3/60` (`5.00%`) → **`A3 = 57/60` (`95.00%`, OutComp=`59/60`)** — **VERIFIED**
- **`M15_3_C4-seed29`**: `A0 = 4/60` (`6.67%`) → **`A3 = 57/60` (`95.00%`, OutComp=`60/60`)** — **VERIFIED**
- **`M15_3_C4-seed43`**: `A0 = 3/60` (`5.00%`) → **`A3 = 57/60` (`95.00%`, OutComp=`60/60`)** — **VERIFIED**

---

## 3. Regression Checks & Explicit Statuses

| Check | Status | Outcome |
|---|---|---|
| `m15_3_smoke_test.py` | **VERIFIED** | Passed (`3,976,472` params, frozen M15.3 intact) |
| `test_m15_4_pilot.py` (9/9 invariants + historical probes/WM) | **VERIFIED** | `9/9` passed (`live_probes=6/10`, `wm_preservation=1.0`) |
| Single / Two / Three-output cardinality checks | **VERIFIED** | `1/1`, `2/2`, `3/3` exact; `0` extra unsupported outputs |
| Partial failure (`div0`) & partial clarification preservation | **VERIFIED** | Valid branch preserved; failing/missing branch explicitly flagged (`PARTIAL_COMPLETE`) |
| Part 6 Optional Training Pilot | **NOT TESTED** | Intentionally omitted: frozen checkpoints preserved per Part 0 and runtime A3 already reached `95.0%` exact task completion (`100.0%` output completeness) |

---

## 4. Files Created (Strictly Isolated) & Checkpoint Hashes

- `training/nla/m23-uir/m15_4_pilot/build_pilot_60q.py`
- `training/nla/m23-uir/m15_4_pilot/m15_4_pilot_60q.jsonl` (`sha256: 84776160806e7f711b41c95ea6367be8059f526e50fc905468719b0b3b9b7e09`)
- `training/nla/m23-uir/m15_4_pilot/m15_4_pilot_60q_sha256.json`
- `training/nla/m23-uir/m15_4_pilot/m15_4_goal_inventory.py`
- `training/nla/m23-uir/m15_4_pilot/m15_4_completion_gate.py`
- `training/nla/m23-uir/m15_4_pilot/m15_4_executor.py`
- `training/nla/m23-uir/m15_4_pilot/eval_m15_4_ab.py`
- `training/nla/m23-uir/m15_4_pilot/test_m15_4_pilot.py`
- `reports/m23-uir/m15_4_pilot/{M15_4_PILOT_REPORT,M15_4_ROOT_CAUSE_AUDIT,M15_4_GOAL_COMPLETION_REPORT,M15_4_MULTI_OUTPUT_REPORT}.md`
- `reports/m23-uir/m15_4_pilot/{eval_A0..eval_A3,ab_summary,regression_checks,m15_4_pilot_60q_sha256}.json`
- `reports/m23-uir/m15_4_pilot/traces/{part1_probe_traces,ab_representative_traces}.json`

**Preserved Checkpoint SHA-256 Hashes (Untouched)**:
- `M15_3_C4-seed17.pt`: `22b670091ab02775235edb484a319dd5c3d977c705be8376987f5ca3ba1d33ac`
- `M15_3_C4-seed29.pt`: `dcfd14e14f1426e4bd3af64099497e60ea685c143f455e24ebedff7ca9193249`
- `M15_3_C4-seed43.pt`: `2e0ab911a71b040e76b50feb0ead1d2f87035c0a515c6186f1e25effeccdfc8f`
- `M15_2_B4-seed43.pt`: `cbf626e71aad6134cc7155b14331a89bf96057d5efaca6941a6d28132e69e42f`
- `E5_MicroCoT-seed43.pt` (U3.1 alias): `8ea399f87faf60423129fced1c7409bb59246e80f0d45cf49b347e0c5001113d`

---

## 5. Exact Reproduction Commands

```bash
cd /home/user/EEA/eaa-agent-platform-infrastructure
training/.venv/bin/python training/nla/m23-uir/m15_4_pilot/build_pilot_60q.py
training/.venv/bin/python training/nla/m23-uir/m15_4_pilot/eval_m15_4_ab.py
training/.venv/bin/python training/nla/m23-uir/m15_4_pilot/test_m15_4_pilot.py
training/.venv/bin/python training/nla/m23-uir/m15_3/m15_3_smoke_test.py
```

---

## 6. Final Recommendation

1. **Promote `GoalInventory` + `CompletionGate` + `OutputSlot` multi-output assembly** as the next stage's core runtime contract (`M15.4`), fixing the `3/60` nested sub-branch decomposition cases (`p43`, `p49`, `p51`) so branch-internal steps also emit explicit `intermediate_goals`.
2. **In a future full M15.4 training stage** (with a new untouched test split, keeping `m15_4_pilot_60q.jsonl` documented as dev-evaluated), train `E5` and `MicroCoTDecoder` directly on multi-goal, multi-output, and partial-clarification trajectories (`[goal_inventory] ... [ans_list]`) so neural Pass-1 extraction aligns natively with the `CompletionGate` without relying on clause-parser fallback.
