# M15.13 Execution Progress Log

**Date:** `2026-12-06`  
**Mode:** Strict CPU-Only Research & Controlled Experimentation (`CUDA_VISIBLE_DEVICES=""`)

---

## Phase-by-Phase Milestone Ledger

1. **Phase 1 — Preservation, Bug Audits & Recovery Verification (`COMPLETE`)**
   - Patched `m15_8/m15_8_eval.py` (`final_result.outputs` + `decoder_and_consistency` extraction) and `m15_8/m15_8_schema.py` (`GOAL_OVERFLOW -> needs_clarification`).
   - Verified `gold_exec = 80/80` (`m15_8_dev_80q`) and `250/250` (`m15_8_blind_250q`), and `A0 = 0.0875`, `M15_5 = 0.1125` on `dev80`.
   - Verified `.pt -> .pt.xz -> .pt` exact SHA-256 lossless recovery (`M15_5_DualMode-seed43.pt` and `stage7_A3_adapter_replay_seed17.pt`) and confirmed `72.71 MB` repo footprint (`55.29 MB` headroom under `128 MB`).
   - Deliverables: `phase1_preservation_check.json`, `M15_13_PHASE1_AUDIT.md`, `M15_13_ARTIFACT_PRESERVATION_PLAN.md`.

2. **Phase 2 — Fine-Grained Failure Diagnosis (`COMPLETE`)**
   - Diagnosed `330` M15.8 items (`m15_8_dev_80q + m15_8_blind_250q`) across exact non-value span leak categories, language (`en/zh/mixed`), goal counts (`1..8/overflow`), operators, and conditionals (`2/34 = 5.88%`).
   - Deliverables: `phase2_failure_diagnosis.json`, `M15_13_FAILURE_ANALYSIS.md`.

3. **Phase 3 — Typed Semantic IR & Independent Bilingual Dataset (`COMPLETE`)**
   - Specified `M1513SemanticIR` (`SemanticNumericSpan`, `SemanticEntity`, `SemanticGoal`, `validate_semantic_ir`, `execute_semantic_ir_sympy`).
   - Independently authored `88` bilingual scenarios (`44 train / 22 dev / 22 diagnostic`) with `0` semantic-family overlap across splits, `0` duplicates, `0` external benchmark overlap, all `16` families covered in every split, and `88/88 (100%)` SymPy Gold Executability.
   - Deliverables: `M15_13_SEMANTIC_IR_SPEC.md`, `M15_13_EXPERIMENT_PLAN.md`, `semantic_training_data.jsonl`, `semantic_dev_data.jsonl`, `semantic_diagnostic_data.jsonl`, `semantic_data_validation.json`.

4. **Phase 4 — Controlled CPU Module Experiments A–E (`COMPLETE`)**
   - Trained compact CPU PyTorch models (`NumericRoleClassifier`, `EntityBindingScorer`, `OperatorAndConditionNet`, `GoalIntentAndClarifyNet`) strictly on `semantic_training_data.jsonl` (`n=44`) across seeds `{17, 29, 43}`, saving stripped weights-only checkpoints (`m15_13/checkpoints/exp_*.pt`).
   - Built & evaluated `IndependentTextToPlanAligner` (`Module E`): `0.0000` false rejection on `44` clean gold IRs, `0.9310` perturbation recall.
   - Deliverables: `numeric_role_results.json`, `entity_binding_results.json`, `operator_semantics_results.json`, `goal_completeness_results.json`, `semantic_alignment_results.json`.

5. **Phase 5 — Independent Backward Verification F1 + F2 (`COMPLETE`)**
   - Evaluated `F1 Mathematical Only`, `F2 Independent Semantic Reconstruction Only`, and `F1+F2 Combined` against M15.12 `SymPy_Baseline` across all `12` controlled corruption categories (`1,625` applicable corruptions on `330` M15.8 items) and `44` M15.13 dev+diag items.
   - Deliverable: `backward_verification_results.json`.

6. **Phase 6 — Integrated End-to-End Ablation Evaluation (`COMPLETE`)**
   - Evaluated `A0`, `E5_MicroCoT`, `M15_5`, and 6 progressive M15.13 integrations (`+A`, `+AB`, `+ABC`, `+ABCD`, `+ABCDE`, `+ABCDEF`) across M15.13 `dev`/`diagnostic`, M15.8 `dev_80q`/`blind_250q`, `m15_8_contrastive_pairs` (`400` pairs), and `m15_12_paraphrase_contrast_diag` (`48` pairs), with Oracle diagnostics strictly segregated.
   - Deliverable: `integrated_evaluation_results.json`.

7. **Phase 7 — Proposal, Final Report & Verified Manifest (`COMPLETE`)**
   - Deliverables: `M15_14_RESEARCH_PROPOSAL.md`, `M15_13_FINAL_REPORT.md`, `final_artifact_manifest.json`.
