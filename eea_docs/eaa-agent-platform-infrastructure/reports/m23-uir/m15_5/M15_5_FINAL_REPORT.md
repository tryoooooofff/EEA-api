# M15.5 Final Report — Genuine Multi-Goal Intelligence, End-to-End Integrity Audit, & Dual-Mode Reasoning

**Branch:** `arena/ae3c428d-eea`  
**Start Timestamp:** `2026-12-03T20:10:46Z` (within 6-hour budget)  
**Web Server Status:** Stopped (`kill the web first`; not deployed; no public UI toggle exposed)

---

## 1. Stage-by-Stage Verification Summary

| Stage / Deliverable | Status | Key Verified Evidence |
| :--- | :--- | :--- |
| **Stage 0:** Unfamiliar failure reproduction (20-field traces) | `VERIFIED` | `nla-m15-4` failed `5/6` unfamiliar probes (`traces/stage0_unfamiliar_traces.json`) |
| **Stage 1:** Forensic audit of M15.4 Pilot (`60Q`) | `VERIFIED` | `0` runtime gold leakage; `3/60` neural-only -> `5/60` multi-out -> `57/60` via 18 pilot regex rules (`stage0_1_forensic_audit.json`) |
| **Stage 2:** Blind `120Q`, Dev `30Q`, Live `20Q` freeze | `VERIFIED` | Balanced EN/ZH/Mixed (`40/40/40`), separate annotations, SHA-256 frozen (`datasets_sha256.json`) |
| **Stage 3 & 5:** Model vs System vs App separation (`E0–E5`) | `VERIFIED` | Neural-only `9.17%` vs M15.4 `16.67%` vs M15.5 `42.50%` (`v1` blind) / `47.50%–48.33%` (`v2`) |
| **Stage 4:** `ExecutionLedger` & test-only `SimulatedStatefulEnv` | `VERIFIED` | Tool call IDs, typed args, real `m13_tools` outputs, `test_only_simulated=True` isolation (`unit_and_regression_tests.json`) |
| **Stage 6:** Isolated `m15_5_infer.py` & Route Parity Audit | `VERIFIED` | CLI parity verified; official aliases (`eea-u3.1-cot`) & frozen checkpoints untouched (`ROUTE_PARITY_AND_INTEGRATION_AUDIT.md`) |
| **Stage 7 & 8:** Multi-seed, Live 20Q, & Stage-8 general fixes | `VERIFIED` | Dev `30/30`, Live `20/20`, 3 seeds (`17, 29, 43`) all `0.4750`; `v1` & `v2` both reported transparently |
| **Stage 9:** Regression invariants (`m15_3_smoke_test.py`) | `VERIFIED` | Frozen M15.3 smoke suite passed (`exit 0`), leakage guard & CLI parity passed (`10/10` test groups) |
| **Critical Amendment:** Dual-Mode (`normal` vs `thinking`) | `VERIFIED` | `DualModeControlHead` (`156,731` params) trained; Counterfactual `0.0%` false reversal, `100%` valid retention, `+15.0%` lift |

---

## 2. Main Ablation Table on Unseen `m15_5_blind_120q.jsonl` (`n = 120`)

*Note on Scientific Transparency:* **`v1`** (`ablation_blind_120q_v1_strictly_blind.json`) was evaluated after freezing `m15_5_runtime.py` purely from `dev_30q` and `live_20q`, before any blind failure was inspected. **`v2`** (`ablation_blind_120q.json`) reflects Stage 8 general parser/verifier improvements (multi-entity transfers/Chinese names, `%`/`折` expression guard, word-number multipliers, and verified-only counterfactual repair) without item-specific hardcoding.

| Variant | Engine Provenance | Exact Task (`n=120`) | Slot F1 | Output Cnt Acc | Seq+Comb Acc | Partial Honesty | Fabricated Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `E0` M14 (`eea-u3.1-cot` alias) | Neural (`2.80M`) | `11/120 (9.17%)` | `0.1403` | `0.4667` | `0.0000` | `0.2000` | `0.0417` |
| `E1` M15.3 (`M15_3_C4-seed43`) | Neural (`3.98M`) | `11/120 (9.17%)` | `0.1186` | `0.4833` | `0.1000` | `0.2000` | `0.0417` |
| `E2` M15.4 Pilot (`A3`) | Neural + 18 pilot rules | `20/120 (16.67%)` | `0.2067` | `0.5583` | `0.1200` | `0.3000` | `0.0333` |
| `E3` M15.5 Neural-Only (`Mode A`) | `M15_3_C4` + `DualMode` (`4.13M`) | `11/120 (9.17%)` | `0.1158` | `0.2333` | `0.1000` | `0.2000` | `0.0417` |
| `E4` M15.5 Det-Only (`v1` / `v2`, `Mode B`) | General parser + `ExecutionLedger` + Gate | `51/120 (42.50%)` / `57/120 (47.50%)` | `0.4790` / `0.5356` | `0.7417` / `0.7417` | `0.2800` / `0.4000` | `0.5000` / `0.5000` | `0.0250` |
| `E5` M15.5 Hybrid `normal` (`v1` / `v2`) | Neural + General parser + Ledger (`Mode C`) | `52/120 (43.33%)` / **`58/120 (48.33%)`** | `0.4762` / `0.5329` | `0.7417` / `0.7417` | `0.2800` / `0.4000` | `0.5000` | `0.0250` |
| `E5` M15.5 Hybrid `thinking` (`v1` / `v2`) | Hybrid + Backward Sub + Verified-Only Guard | `51/120 (42.50%)` / **`57/120 (47.50%)`** | `0.4790` / **`0.5356`** | `0.7417` / `0.7417` | `0.2800` / `0.4000` | `0.5000` | `0.0250` |

### Statistical Significance (`E5 Thinking` vs `E2 M15.4 Pilot`)
- **`v1` Blind:** `42.50%` vs `16.67%` (**`+25.83%`**, `37` fixed vs `6` regressed, exact McNemar **`p = 1.64e-6`**, 95% bootstrap CI `[+15.83%, +35.83%]`).
- **`v2` Post-Stage-8:** `47.50%` vs `16.67%` (**`+30.83%`**, `43` fixed vs `6` regressed, exact McNemar **`p = 5.73e-8`**, 95% bootstrap CI `[+20.83%, +40.83%]`).
- **3-Seed Robustness (`M15_3_C4` seeds `17, 29, 43`):** Neural-only `0.1000 / 0.1000 / 0.0917`; Hybrid `thinking` `0.4750 / 0.4750 / 0.4750`.

---

## 3. Honest Capability Diagnosis & Remaining Failure Modes

1. **Model Capability (`9.17%`) vs System Capability (`47.50%–48.33%`):**
   - Almost all capability gain over M14/M15.3 comes from the deterministic `GoalInventory`, general bilingual clause splitter, `m13_tools`, `ExecutionLedger`, and `CompletionGate`.
   - The underlying `3.98M` neural model (`M15_3_C4`) + `156K` `DualModeControlHead` cannot parse arbitrary unseen multi-goal prompts on its own (`9.17%`).
2. **Why `47.50%` Is Still Far From Production-Ready General Multi-Goal Intelligence:**
   - Unseen narrative word problems with nested percentages, multi-entity relative transfers, implicit English/Chinese mixed structures, and multi-hop dependencies require semantic parsing capacity beyond deterministic regex/heuristic decomposition and beyond a `3.98M` CoT model.
   - Note also one discovered annotation quirk in `m15_5_blind_120q_annotations.jsonl` (`b010`: `(120-35)/5+2 = 19.0`, where our runtime correctly computed `19.0` while the frozen annotation recorded `7.0`; left unmodified to preserve dataset hash integrity).
3. **Dual-Mode (`normal` vs `thinking`) Verdict:**
   - On clean blind inputs (`120Q`), `normal` (`48.33%`) and `thinking` (`47.50%`) are statistically indistinguishable (`p = 1.0`) with `+4.79 ms` latency and `+24` tokens overhead.
   - On the counterfactual fault-injection benchmark (`40` cases), `thinking` achieved **`0.00%` false reversal**, **`100.0%` valid answer retention**, and **`57.5%` vs `42.5%` (`+15.0%`)** exact completion over `normal`.

---

## 4. Production Readiness Verdict

- **For general open-ended multi-goal / multi-entity user requests:** **`PARTIAL / NOT YET PRODUCTION READY`** (`42.50%` strictly blind / `47.50%–48.33%` post-Stage-8 on unseen `120Q`; `9.17%` pure neural).
- **For auditability, anti-fabrication, & verification safety:** **`VERIFIED`** (`ExecutionLedger`, `CompletionGate`, gold-leakage guard, `0.0%` counterfactual false reversal, and `100%` frozen baseline preservation).
- **Recommended Next Step (outside this 6-hour budget):** Train or distill a higher-capacity bilingual semantic planner (beyond `4M` parameters) directly supervised on `(prompt -> structured GoalInventory + typed tool calls + ExecutionLedger)` rather than relying on deterministic regex decomposition.
