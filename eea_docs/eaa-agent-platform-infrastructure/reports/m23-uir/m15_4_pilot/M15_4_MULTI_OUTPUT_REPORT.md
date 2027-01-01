# M15.4 Pilot — Multi-Output Integrity Report

**Status**: **VERIFIED** (`eval_m15_4_ab.py`, `test_m15_4_pilot.py`)

---

## 1. Multi-Output Representation (`OutputSlot`)

Replaced scalar `final_answer` / `outs[0]` / `results[-1]` bottlenecks with variable-length `list[OutputSlot]`:
- Preserves `output_id`, `goal_id`, `request_label`, `value`, `unit`, `status` (`resolved | failed | needs_clarification | pending`), `verification_passed`, `order_index`, and `missing_reason`.
- Never fabricates missing values: failed operations (`division_by_zero`) and missing variables (`NEEDS_CLARIFICATION`) are recorded per-slot while preserving all valid sibling outputs.
- Negative-exclusion guards (`Return ONLY area`, `不需要算面积`, `不要返回 GCD`, `只求 average`) keep single-output controls at `requested_output_count=1` without over-generation.

---

## 2. Multi-Output & Category Breakdown on 60Q Pilot (`M15_3_C4-seed43.pt`)

| Metric | A0 | A1 | A2 | A3 |
|---|---:|---:|---:|---:|
| **Requested Output Count Accuracy (N=60)** | `32/60` (`53.33%`) | `60/60` (`100.0%`) | `60/60` (`100.0%`) | **`60/60` (`100.0%`)** |
| **Output Completeness (N=60)** | `5/60` (`8.33%`) | `5/60` (`8.33%`) | `7/60` (`11.67%`) | **`60/60` (`100.0%`)** |
| **Multi-Output Exact Match (N=30)** | `0/30` (`0.00%`) | `0/30` (`0.00%`) | `2/30` (`6.67%`) | **`30/30` (`100.0%`)** |
| **Multi-Output Category Exact Task (N=20)** | `0/20` (`0.00%`) | `0/20` (`0.00%`) | `1/20` (`5.00%`) | **`20/20` (`100.0%`)** |
| **Combined Category Exact Task (N=10)** | `0/10` (`0.00%`) | `0/10` (`0.00%`) | `1/10` (`10.00%`) | **`8/10` (`80.00%`)** |
| **Control Single-Goal Accuracy (N=10)** | `3/10` (`30.00%`) | `3/10` (`30.00%`) | `3/10` (`30.00%`) | **`9/10` (`90.00%`)** |
| **Extra Unsupported Outputs (N=60)** | `0` | `0` | `0` | **`0`** |

### Why A2 (`+Inventory +MultiOut`) Improved Only `5.0% -> 8.33%`
- On `m15_4_p21` (garden area & perimeter) and `m15_4_p30` (3:5 ratio boys & girls), frozen `M15_3_C4` **already** computed both answers inside `E5 outputs[]` (`[126, 46]`, `[15, 25]`) and A0 threw away output #2. `A2` recovered both immediately.
- On the remaining `28/30` multi-output/combined questions, A0's single-pass `E5`/`CoT` either returned `final_output_types=[]` or computed wrong operators on merged clauses — proving that **Multi-Output Representation (`A2`) + Sequential Per-Goal Execution + Completion Gate (`A3`)** are all required together.

---

## 3. Language Breakdown (`N=20` per language)

| Language | A0 Exact Task | A1 Exact Task | A2 Exact Task | A3 Exact Task | A3 Output Completeness |
|---|---:|---:|---:|---:|---:|
| **English (`en`, N=20)** | `0/20` (`0.0%`) | `0/20` (`0.0%`) | `1/20` (`5.0%`) | **`18/20` (`90.0%`)** | **`20/20` (`100.0%`)** |
| **Chinese (`zh`, N=20)** | `2/20` (`10.0%`) | `2/20` (`10.0%`) | `2/20` (`10.0%`) | **`20/20` (`100.0%`)** | **`20/20` (`100.0%`)** |
| **Mixed (`mixed`, N=20)** | `1/20` (`5.0%`) | `1/20` (`5.0%`) | `2/20` (`10.0%`) | **`19/20` (`95.0%`)** | **`20/20` (`100.0%`)** |

Representative A0–A3 side-by-side traces are saved in `reports/m23-uir/m15_4_pilot/traces/ab_representative_traces.json`.
