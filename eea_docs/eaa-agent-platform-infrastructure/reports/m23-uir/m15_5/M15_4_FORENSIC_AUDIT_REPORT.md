# M15.5 Stages 0–1 Forensic Audit Report: Why M15.4's `95%` (`57/60`) Collapsed in Real User Testing

**Status:** `VERIFIED`  
**Audit Date (UTC):** 2026-12-03  
**Primary Artifacts:**  
- `reports/m23-uir/m15_5/stage0_1_forensic_audit.json`  
- `reports/m23-uir/m15_5/traces/stage0_unfamiliar_traces.json`  
- `reports/m23-uir/m15_5/eval/ablation_blind_120q_v1_strictly_blind.json`  
- `reports/m23-uir/m15_5/frozen_baselines_sha256.txt`

---

## 1. Executive Answer

M15.4 Pilot reported **57/60 (95.0%)** exact task completion on `m15_4_pilot_60q.jsonl`, yet failed **5/6 (83.3%)** unfamiliar user probes in Stage 0 and scored only **20/120 (16.67%)** on the unseen blind benchmark `m15_5_blind_120q.jsonl`.

The forensic decomposition proves why:
1. **No runtime gold-field leakage existed** (`0` gold-field imports or answer lookups in `m15_4_pilot/`).
2. **Neural model capability (`A0` / `A2`) was only `3/60 (5.00%)`–`5/60 (8.33%)`** on `m15_4_pilot_60q.jsonl` and **`11/120 (9.17%)`** on `m15_5_blind_120q.jsonl`.
3. **The remaining `+52/60 (+86.67%)` lift in M15.4 came entirely from deterministic regex/heuristic rules**, specifically **18 pilot-tuned regex branches** in `m15_4_goal_inventory.py` and `m15_4_executor.py` that matched exact phrasing templates from `m15_4_pilot_60q.jsonl` (e.g., `"valid and invalid"`, `"Step 1:"`, `"A number multiplied by..."`, `"double it ... before tripling"`).
4. **Once phrasing varied even slightly**, those brittle rules fell back to either wrong single-goal extraction or the weak `3.98M` neural checkpoint (`9.17%`), causing immediate user-facing failure.

---

## 2. Stage 0 Unfamiliar User Probe Reproduction (20-Field Traces)

Full 20-field traces are saved in `reports/m23-uir/m15_5/traces/stage0_unfamiliar_traces.json`.

| Probe ID | Category | Expected | `nla-m15-4` (`M15_3_C4-seed43`) Result | Verdict | Root Cause |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `s0_seq_unfamiliar` | Sequential (EN) | `[35.0]` | `[35.0]` | `PASS` | Explicit `then split` matched clause splitter |
| `s0_seq_implicit_zh` | Sequential (ZH) | `[19.0]` | `[85.0]` (wrong) | `FAIL` | `每 5 箱装一车` / `算完之后再每车加装 2 箱` missed by pilot regex |
| `s0_multi_unfamiliar` | Multi-output (EN) | `[210.0, 12600.0]` | `[210.0]` (missing seconds) | `FAIL` | Only matched single conversion template; silent missing output |
| `s0_multi_casual_zh` | Multi-output (ZH) | `[126.0, 112.0]` | `FAILED (unable_to_bind)` | `FAIL` | Casual `"帮我顺便算两件事：...还有..."` bypassed multi-output rules |
| `s0_combined_unfamiliar` | Combined (EN) | `[38.0, 17.0, 55.0]` | `[23.0, 17.0, 40.0]` | `FAIL` | `"double 15 items and add 8 more"` dropped `double` (`15+8=23`) |
| `s0_partial_3tasks` | Partial (EN) | `[96.0, NEEDS_CLARIFICATION, 33.0]` | `[96.0, 33.0]` | `FAIL` | Missing unknown middle branch; dropped requested clarification slot |

**Stage 0 Summary:** `nla-m15-4` passed **1/6 (16.7%)** unfamiliar probes. In addition, `m15_4_executor.py` lacked per-tool-call IDs and typed argument records (`ExecutionLedger`).

---

## 3. Stage 1 Forensic Decomposition of `m15_4_pilot_60q.jsonl`

| Variant | Provenance | `m15_4_pilot_60q` Exact | Unseen `m15_5_blind_120q` Exact |
| :--- | :--- | :--- | :--- |
| `A0` (Neural scalar `M15_3_C4`) | Neural only | `3 / 60 (5.00%)` | `11 / 120 (9.17%)` |
| `A2` (Neural + multi-output head) | Neural only | `5 / 60 (8.33%)` | `11 / 120 (9.17%)` |
| `A3` (`nla-m15-4` full pilot) | Neural + 18 pilot regex rules | **`57 / 60 (95.00%)`** | **`20 / 120 (16.67%)`** |
| **Deterministic Rule Lift (`A3 - A2`)** | **Heuristic rules** | **`+52 / 60 (+86.67%)`** | **`+9 / 120 (+7.50%)`** |

### Identified Overfit / Brittle Pilot Patterns (18 Rules)
Recorded in `stage0_1_forensic_audit.json`, including template-bound triggers such as:
- Hardcoded literal sub-clause keywords tied to pilot items (`"gross"`, `"net"`, `"Step 1"`, `"valid"`, `"box"`, `"before tripling"`, `"average"` without general multi-stat parsing, `"and also"` / `"separately"` without general Chinese/mixed conjunction splitting).
- In-pilot test gap: all 60 pilot questions were constructed synchronously with `m15_4_goal_inventory.py` and `m15_4_executor.py`, inflating apparent capability from `16.67%` (unseen generalization) to `95.00%` (in-distribution template match).

---

## 4. Capability Attribution Verdict

- **Model Capability (Neural `3.98M`):** `9.17%` on blind 120Q (`PARTIAL` on single-step scalar problems; `FAILED` on multi-goal/multi-output).
- **M15.4 System Capability:** `16.67%` on blind 120Q (`FAILED` as a general multi-goal solver despite `95%` on its own 60Q pilot).
- **Application Capability:** Correctly routed `/api/nla/m15-4/infer` to `m15_4_infer.py` (`VERIFIED` in earlier port `3002` checks; server currently stopped per user instruction).
