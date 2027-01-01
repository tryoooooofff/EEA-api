# NLA M13 — Working Memory, Coupled Consistency Decoder & TS Verifier Report (`m13-working-memory-decoder-and-verifier-report.md`)

**Modules:**
- `training/nla/m23-uir/m13/m13_working_memory.py`
- `training/nla/m23-uir/m13/m13_decoder.py`
- `training/nla/m23-uir/m13/m13_runtime.py`
- `src/lib/nla/m22/types.ts` & `src/lib/nla/m22/plan-verifier.ts`

---

## 1. Persistent Multi-Turn Working Memory & Pre-Tool Clarification Gate (`E4`)

Frozen M12 treated every prompt as stateless and executed tools even when `missing_info == "missing"` or `ambiguity == "ambiguous"`. M13 introduces `WorkingMemoryState`:
- Tracks persistent turn history, grounded quantities (`active` vs `superseded`), missing slots, clarification status (`clear | missing_info | needs_clarification | input_overflow`), and explicit user corrections (`"actually I meant X instead of Y"`, `"改成X"`, ordinal replacements).
- On Turn 1 when `missing_info` or `ambiguity` triggers, `run_m13_turn()` **blocks tool execution pre-tool** (`blocked_pre_tool = True`, `outputs = []`) and records the missing slot in Working Memory.
- On Turn 2 (`ingest_turn()`), follow-up quantities or disambiguation instructions consolidate cleanly with `<turn_sep>` (or supersede corrected values in place with `<corr_tag>`) so the neural policy resolves the complete problem cleanly (verified live on `FQ11` ZH missing unit price `28 × 145 = 4060`, `FQ12` EN disambiguation `72 - 27 = 45`, and retired `Q12` `32 × 185 = 5920`).

### Controlled E4 Ablation (`E7_cycle2_full.json` vs `E4_ablation_no_wm_gate.json`)

| Condition (Identical Checkpoint `E7_cycle2_biattn_full-seed29.pt`) | Benchmark B (30) | `M12_ACC` (300) | `S6_ACC` (300) |
|---|---:|---:|---:|
| **WM + Clarification Gate ON (`E7_cycle2_full`)** | **`28/30 (93.33%)`** | **`66.67%`** | **`68.67%`** |
| **WM + Clarification Gate OFF (`E4_ablation_no_wm_gate`)** | `21/30 (70.00%)` | `62.00%` | `58.33%` |
| **Causal Impact of Working Memory + Pre-Tool Gate** | **`+23.33%` (+7 tasks)** | **`+4.67%`** | **`+10.34%`** |

Turning off Working Memory & the Clarification Gate caused immediate failure across every multi-turn, missing-info, ambiguity, and correction task (`B20`–`B26`).

---

## 2. Coupled Consistency Decoder & Goal-Local Output Binding (`E5`)

- **Training-time Coupled Consistency Loss:** In `m13_trainer.py`, a soft consistency loss (`weight = 0.25`) aligns the expected number of active outputs `E[num_outputs]` with `sum_k (1 - P(parsed_types[k] == none))`, directly coupling the two heads in gradient space.
- **Inference-time Constrained Consistency Decoder (`m13_decoder.py`):** Explicitly enforces precedence (`missing_info`/`ambiguous`/`output_overflow` always override stale `parsed_types`), detects raw disagreements between `num_outputs` and non-`none` slots, promotes genuine high-mass secondary slots (`min_promote_prob = 0.12`), and logs `raw_head_disagreement` vs `final_head_disagreement` + `recovery_action`.
- **Empirical Verification:**
  - Across all 6 final `E8` checkpoints on strictly held-out **Benchmark C (30 prompts × 6 models = 180 runs)**, coupled training + decoding achieved **`0` raw head disagreements and `0` final head disagreements (`0.0%`)**!
  - In controlled ablation (`E5_ablation_no_consistency.json` vs `E7_cycle2_full.json`), disabling consistency decoding reduced `M12_ACC` from `66.67%` to `66.00%` (`-0.67%`), while unit tests in `diagnostics/m13_tests.py` explicitly verify synthetic disagreement recovery (`num_outputs=2` vs 1 argmax slot → exact recovery to 2 slots).
- **Goal-Local `bind_ref` Verification Fix (`m13_runtime.py`):** Caught during Cycle 1 white-box traces on multi-output episodes (where goal 1's `verify/bind_output` pointed back to goal 0's stale result slot), `m13_runtime.py` now checks `expected_latest_ref` for the currently active goal and logs `stale_bind_ref_corrected` whenever corrected.

---

## 3. E6 TypeScript Verifier Hardening (`src/lib/nla/m22/plan-verifier.ts`)

During preflight, we discovered that `src/lib/nla/m22/plan-verifier.ts` entered an **infinite loop** when `NaN` or `±Infinity` reached `hcfOf()` / `lcmOf()` (Euclid's `while (b !== 0)` never terminates on `NaN` because `NaN !== 0` is always `true`).

**Hardening Applied (`types.ts` + `plan-verifier.ts`):**
- Added strict `Number.isFinite` and `Number.isSafeInteger` guards before all arithmetic, integer divisibility, GCD/HCF, and LCM operations.
- Added bounded Euclid iteration guard and explicit zero-denominator rejection with structured `VerifierError` codes.
- Verified with **7 adversarial TS torture tests** (`NaN`, `Infinity`, `-Infinity`, `Number.MAX_SAFE_INTEGER + 10`, zero divisor, negative/zero GCD/LCM, mixed malformed plans) — all rejected cleanly in `<5 ms` — and **`npm run typecheck` (`tsc --noEmit`) PASS**.
