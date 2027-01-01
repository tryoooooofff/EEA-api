# NLA M15.13 Phase 1 — Asset Recovery, Code Bug Fixes & Evaluation Audit

**Date**: `2026-12-06`  
**Compute Environment**: Strict CPU-Only (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`, `torch 2.15.0`, `sympy 1.14.0`, `numpy 2.4.6`, `tokenizers 0.23.3`)

---

## 1. Confirmed M15.12 Code Fixes Preserved & Audited

| Issue | Affected Code | Root Cause | Fix Applied & Verified | Affected Metrics & Reports |
|---|---|---|---|---|
| **Fix 1: `A0` output extractor key bug** | `training/nla/m23-uir/m15_8/m15_8_eval.py` (`evaluate_stage0_baselines_on_records`, lines 272–276) | Read `res.get("final", {})` + `fin.get("value")` instead of `res.get("final_result", {})` -> `outputs` + `decoder_and_consistency`, silently treating every resolved `A0` prediction as `needs_clarification`. | Patched `m15_8_eval.py` to read `final_result` -> `outputs` and `decoder_and_consistency`. Verified live on `m15_8_dev_80q`: `A0` changed from `4/80 (0.0500)` to **`7/80 (0.0875)`**. | **Recomputed**: `m15_8_dev_80q` `A0 = 0.0875` (`7/80`); `m15_8_blind_250q` `A0 = 0.0720` (`18/250`). **Historical reports still containing the unfixed `0.0500` artifact (left unmodified per non-rewriting rule)**: `reports/m23-uir/m15_9/baseline_and_failure_audit.json` (`dev80_stage0_baselines.A0_M14_S2_12M_A3_E5`). Note: `m15_8_stage0_baseline_and_failure_audit.py` was audited and confirmed **NOT affected** (it already read `tr.get("final_result", {})`). |
| **Fix 2: `GOAL_OVERFLOW` strict executor status** | `training/nla/m23-uir/m15_8/m15_8_schema.py` (`execute_m15_8_plan_strict`, lines 418–434) | `validate_m15_8_plan` rejected `9 > 8` goals with `explicit_goal_overflow:9>8`, and `execute_m15_8_plan_strict` unconditionally mapped `!valid` to `status="failed"` instead of `"needs_clarification"`. | Patched `m15_8_schema.py` so pure `explicit_goal_overflow` (`plan.goal_overflow=True`) marks `inv.mark_clarify` and emits `status="needs_clarification"`. Verified gold execution sanity: **`80/80 (1.0000)`** on `dev_80q` (up from `79/80`) and **`250/250 (1.0000)`** on `blind_250q` (up from `248/250`). | **Affected historical metrics**: `M15.12` Phase 1/3 `C_full_OracleSemanticIR_strict_exec` reported `327/330 (0.9909)` before this fix; post-fix it reaches **`330/330 (1.0000)`**. Historical `m15_12` JSONs remain preserved unmodified as pre-fix snapshots. |

---

## 2. Surviving vs Missing Assets Audit

- **Missing / Unavailable on Disk** (not fabricated, not substituted):
  - `training/nla/m23-uir/m15_11/` (`m15_11_benchmark_190q.jsonl`, `m15_11_evaluator.py`, etc.) and `reports/m23-uir/m15_11/` (`final_audit_and_manifest.json`)
  - `training/nla/m23-uir/m15_10/` (`M15_10_H4_s2ft_seed{43,29,17}_compact.pt.xz`, `M15_10_H4_exp_gcv_domain_seed43_compact.pt.xz`, `m15_10_models.py`)
  - Historical checkpoints already absent in M15.9: `M15_8_Planner_A5_best.pt`, `N4_seed43.pt`, `M15_3_C4-seed43.pt`
- **Surviving Authentic Frozen Assets Verified**:
  - `A0_M14_S2_12M_A3_E5` (`s2_12m_kaggle_14m_infer_fp16.zip` + `stage7_A3_adapter_replay_seed17.pt` + `E5_CorefCombined-seed43.pt`, `19.38M` params)
  - `E5_MicroCoT-seed43.pt` (`M14MicroCoTModel`)
  - `M15_5_Deterministic_Runtime` (`m15_5_runtime.py`) & `M15_5_DualMode-seed43.pt` (`156,731` params)
  - `E8_M13BiAttnFlash-seed43.pt`, `E8_M13BiAttnCompact-seed29.pt`, `stage6-Aplusplusplus-seed{43,29,17}.pt`
  - Frozen benchmarks: `m15_8_dev_80q_annotations.jsonl` (`80`), `m15_8_blind_250q_annotations.jsonl` (`250`), `m15_8_contrastive_pairs.jsonl` (`400` pairs / `800` questions), `m15_5_blind_120q_annotations.jsonl` (`120`), plus `M15.12` artifacts (`reports/m23-uir/m15_12/`).
- **Non-Comparability Note**: Any M15.13 score measured on `m15_8_dev_80q` / `m15_8_blind_250q` / `semantic_diag_heldout` **cannot** be directly equated to historical `M15.11 190q` or `M15.10 H4` numbers until those original files are restored.

---

## 3. Existing Semantic IR & Grounding Infrastructure Inspection

- `m15_8_schema.py` already provides `M158PlanGraph` (`intent`, `goals`, `span_roles`, `span_entity_ids`, `entities`, `needs_clarification`, `goal_overflow`) and strict execution via `execute_m15_8_plan_strict`.
- **Gaps identified in `m15_8_schema.py` relative to M15.13 requirements**:
  1. `RawNumberSpan` lacks explicit unit extraction, `numeric_type`, `is_operand` / `is_constraint` / `is_identifier_or_distractor`, and confidence scores.
  2. `entities` tracks only `{entity_idx, name}` — no aliases, pronouns, cross-sentence coreference chains, or explicit `entity -> variable -> quantity` bindings.
  3. Goals lack explicit `direction`, `unit_in`/`unit_out`, `is_user_goal` vs `is_supporting_op`, `unsupported_assumptions`, `contradictions`, and independent text-to-IR evidence alignment checks.
- M15.13 will extend this cleanly into a typed `M1513SemanticIR` (`m15_13_semantic_ir.py`) with lossless downward compilation to both `SymPy` and `M158PlanGraph`.
