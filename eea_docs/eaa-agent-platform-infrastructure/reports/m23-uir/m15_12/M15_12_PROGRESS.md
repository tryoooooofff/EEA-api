# NLA M15.12 Progress Log

**Branch**: `arena/ae3c428d-eea`  
**Execution Mode**: Strict CPU-Only (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`, 2 CPUs, 3.8 GiB RAM, 0B swap)  
**Final Status**: **PARTIAL** — Full diagnostic suite (Phases 1–7) executed on all surviving frozen assets (`A0_M14_S2_12M_A3_E5`, `E5_MicroCoT-seed43`, `M15_5_Deterministic_Runtime`, `M15_5_DualMode-seed43`) and surviving benchmarks (`m15_8_dev_80q`, `m15_8_blind_250q`, `m15_8_contrastive_pairs`, `m15_5_blind_120q`); direct re-evaluation of `M15_10` H4 checkpoints on `M15_11` 190q remains **BLOCKED** because `training/nla/m23-uir/m15_11/`, `reports/m23-uir/m15_11/`, and `training/nla/m23-uir/m15_10/` are absent on disk after container rollback from the `~128 MB` patchset ceiling (`71.91 MB` restored state).

## Stage Log
- **Phase 1 — Asset Preservation, Environment & Blocker Audit**:
  - Script: `training/nla/m23-uir/m15_12/m15_12_phase1_audit.py`
  - Report: `reports/m23-uir/m15_12/phase1_asset_and_blocker_audit.json`
  - Verified `15` surviving frozen assets (SHA-256) and documented `11` missing `m15_11`/`m15_10`/`m15_8_ckpt`/`m15_6`/`m15_3` artifacts.
  - Discovered `3/330` `GOAL_OVERFLOW` status-mapping bug in frozen `m15_8_schema.execute_m15_8_plan_strict` (`327/330 = 0.9909` gold sanity).
- **Phase 2 — Baseline Reproduction & Individual Failure Forensic Taxonomy**:
  - Script: `training/nla/m23-uir/m15_12/m15_12_baseline_and_failure.py`
  - Reports: `reports/m23-uir/m15_12/baseline_reproduction.json`, `reports/m23-uir/m15_12/failure_taxonomy.json`
  - Discovered frozen `m15_8_eval.py` line 269 adapter bug (`res.get("final")` instead of `res.get("final_result")`).
  - Evaluated `A0` (`7/80 = 8.75%` dev, `18/250 = 7.20%` blind), `E5_MicroCoT` (`3/80 = 3.75%`, `6/250 = 2.40%`), `M15_5` (`9/80 = 11.25%`, `25/250 = 10.00%` normal=thinking; `57/120 = 47.50%` on `m15_5_blind_120q`), and `DualModeControlHead` on `E5_MicroCoT`.
  - Categorized all `330` M15.8 items by earliest observable error & co-occurrence.
- **Phase 3 — Mandatory Oracle Ablation Study (Conditions A–E + Isolated Components)**:
  - Script: `training/nla/m23-uir/m15_12/m15_12_oracle_ablation.py`
  - Report: `reports/m23-uir/m15_12/oracle_ablation_results.json`
  - All oracle rows explicitly tagged `ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT`.
  - Measured `A` (`7.58%` / `10.30%`) -> `B` (`10.61%` / `11.21%`) -> `C_iso4` (`16.36%`) -> `C_full` (`99.09%`) -> `D_SymPy` (`100.00%`) -> `E_OracleSelect` (`19.70%`).
- **Phase 4 — Autonomous Equation Generation & Paraphrase / Minimal-Contrast Invariance**:
  - Script: `training/nla/m23-uir/m15_12/m15_12_equation_and_invariance.py`
  - Probe Data: `training/nla/m23-uir/m15_12/data/m15_12_paraphrase_contrast_diag.jsonl` (`48` pairs = `96` items)
  - Report: `reports/m23-uir/m15_12/equation_generation_results.json`
  - Scored 8 equation-generation metrics across `330` items, `400` surviving `m15_8_contrastive_pairs` (`800` items), and `48` new bilingual paraphrase/contrast pairs.
- **Phase 5 — Autonomous Backward Reasoning, 12-Category Error Injection & Constraint Verification**:
  - Script: `training/nla/m23-uir/m15_12/m15_12_backward_and_constraints.py`
  - Reports: `backward_verification_results.json`, `controlled_error_injection_results.json`, `constraint_verification_results.json`
  - Evaluated natural errors (`330` items), negative controls (`327` clean items), all `12` controlled corruption types, and `30` domain/logical constraint edge cases.
- **Phase 6 & 7 — Research Proposal, Manifest & Final Report**:
  - Script: `training/nla/m23-uir/m15_12/m15_12_build_manifest.py`
  - Deliverables: `M15_13_RESEARCH_PROPOSAL.md`, `M15_12_FINAL_REPORT.md`, `final_artifact_manifest.json`.
