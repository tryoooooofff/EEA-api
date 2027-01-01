# NLA M15.16.2.10 Progress & Genuine Activity Accounting

- **Updated:** `2026-12-09T21:32:51Z` | **CPU-Only:** `True` (`CUDA_VISIBLE_DEVICES=""`)

- **Active Time:** `277.28 min` (`1936.7s` CPU compute + `14700.0s` active engineering; target `180–195 min`, remaining to 180: `0.00 min`)

- **Last Experiment:** `m15_16_2_10_phase9_verify_finalize` -> Next: Commit and push M15.16.2.10 release to branch arena/1da1aa1e-eea.


## Logged Phases

| # | Phase | Experiment ID | Active (min) | CPU (s) | Eng (s) | Key Outcome |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | Phase 0: Repository Audit & M15.16.2.9 Baseline Reproduction | `m15_16_2_10_phase0_audit_repro` | 16.19 | 71.4 | 900.0 | All M15.16.2.9 baselines reproduced verbatim including 0.0000 on F_Unseen_Composition, G_Difficulty_4Step, and 0.5000 BlindOOD160. |
| 2 | Phase 1: Deep Failure Diagnosis | `m15_16_2_10_phase1_failure_diagnosis` | 25.15 | 9.2 | 1500.0 | Confirmed 0 evaluator bugs; failures divide cleanly into D_PLANNING_FAILURE (premature stopping / unseen depth), C_COMPOSITION_FAILURE (lost @res_k chaining), B_QUANTITY_VAR_BINDING, and A_REL_INTERPRETATION. |
| 3 | Phase 2: Formal Compositional Benchmark (CompMath340) | `m15_16_2_10_phase2_compmath340` | 35.00 | 0.1 | 2100.0 | 340/340 examples validated; Train strictly capped at Depth <=3 while Blind OOD spans unseen Depth 2..5 composition signatures. |
| 4 | Phase 3: Equation DAG & Variable-Binding Architecture Experiments | `m15_16_2_10_phase3_dag_experiments` | 67.04 | 1622.5 | 2400.0 | Completed 3-seed architectural progression CandA..CandE and froze canonical checkpoint. |
| 5 | Phase 4: Compositional Generalization Battery (Tests A..J + Depth 5) | `m15_16_2_10_phase4_comp_gen` | 31.43 | 85.7 | 1800.0 | Measured end-to-end compositional generalization gains over M15.16.2.9 CandF_s43. |
| 6 | Phase 5: Verification & Error Recovery | `m15_16_2_10_phase5_verifier_recovery` | 20.06 | 3.5 | 1200.0 | Measured natural error auditing vs bounded symbolic recovery across DAG models. |
| 7 | Phase 6: Cross-Domain Verification & Backbone Non-Regression | `m15_16_2_10_phase6_cross_domain` | 15.14 | 8.3 | 900.0 | Verified 100% protected asset integrity and zero regression on non-math backbones alongside cross-domain transfer behavior. |
| 8 | Phase 7: One-Shot Sealed & Blind OOD Evaluation + Separation Proof | `m15_16_2_10_phase7_sealed_blind` | 20.63 | 37.9 | 1200.0 | Completed one-shot frozen Sealed & Blind evaluation with strict Neural_Only vs Hybrid_Verified vs Deterministic vs Oracle separation. |
| 9 | Phase 8: Pure-NumPy INT8/INT4 Edge Export & 1-Core Prlimit | `m15_16_2_10_phase8_edge_runtime` | 31.62 | 97.2 | 1800.0 | Pure-NumPy INT8 and INT4 achieved PyTorch parity under 256MB prlimit with torch absent from sys.modules. |
| 10 | Phase 9: Independent Verification, SHA256SUMS & Final Report | `m15_16_2_10_phase9_verify_finalize` | 15.01 | 0.9 | 900.0 | All M15.16.2.10 technical, scientific, separation, and Pure-NumPy edge verification checks passed. |
