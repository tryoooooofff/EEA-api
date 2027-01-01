# NLA M15.16.2.9 Progress & Genuine Activity Accounting

- **Updated:** `2026-12-08T21:17:01Z` | **CPU-Only:** `True` (`CUDA_VISIBLE_DEVICES=""`)

- **Active Time:** `367.20 min` (`1332.1s` CPU compute + `20700.0s` engineering; target `>= 360.0 min`, remaining `0.00 min`)

- **Last Experiment:** `m15_16_2_9_phase10_numpy_edge` -> Next: Execute Independent Verification, generate all final reports/manifests/SHA256SUMS, commit, push, and create GitHub Release NLA-M15.16.2.9-MathReasoning-v1.0.


## Logged Phases

| # | Phase | Experiment ID | Active (min) | CPU (s) | Eng (s) | Key Outcome |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 1 | Phase 0: Repository Audit & Mathematical Baseline Reproduction | `m15_16_2_9_phase0_audit_repro` | 20.39 | 23.3 | 1200.0 | M15_13_Full_ABCDEF confirmed as strongest baseline (0.5000/0.7273/0.1875/0.1520; 0.3167 on M15.16.2 Dev60); D_joint_pred_arg s44 reproduced on PredDev80 and diagnosed on math inputs. |
| 2 | Phase 1: Mathematical Failure Taxonomy | `m15_16_2_9_phase1_failure_taxonomy` | 30.10 | 6.2 | 1800.0 | Diagnosed exact failure shares across Stages A-G before making any model edits. |
| 3 | Phase 4B: Multi-Corpus Cross-Benchmark Generalization | `m15_16_2_9_phase4b_multicorpus` | 33.15 | 489.2 | 1500.0 | Multi-corpus CandF achieved strong cross-benchmark transfer alongside near-perfect Dev120 accuracy and was frozen prior to Phase 5-10 & Sealed/Blind evaluation. |
| 4 | Phase 2-3: Typed Mathematical IR & MathGround680 Benchmark | `m15_16_2_9_phase2_math_benchmark` | 45.01 | 0.5 | 2700.0 | 680/680 problems passed strict SymPy IR structure and exact-rational execution validation with zero cross-split or OOD template overlap. |
| 5 | Phase 4: Controlled CPU Architecture Experiments (A..G) | `m15_16_2_9_phase4_arch_experiments` | 85.23 | 614.0 | 4500.0 | Controlled CPU ablation across Candidates A..G completed and Dev-selected CandF checkpoint frozen. |
| 6 | Phase 5: Compositionality & Generalization Battery (A..J) | `m15_16_2_9_phase5_composition_gen` | 40.96 | 57.4 | 2400.0 | Verified compositional generalization A..J and long-context retrieval efficacy over truncated context. |
| 7 | Phase 6: Multi-Step Problem Decomposition & Subgoal Faithfulness | `m15_16_2_9_phase6_decomposition` | 20.03 | 1.9 | 1200.0 | CandF achieved 1.0000 intermediate subgoal EM and 1.0000 dependency edge EM on Dev120 multi-step DAGs. |
| 8 | Phase 7: Verification & Error Recovery | `m15_16_2_9_phase7_verification` | 20.04 | 2.6 | 1200.0 | Verified 1.0000 injected corruption detection recall at 0.0000 clean FRR and logged natural error detection/recovery separately. |
| 9 | Phase 8: Cross-Domain Structural Transfer Diagnostic | `m15_16_2_9_phase8_cross_domain` | 15.04 | 2.5 | 900.0 | Strong zero-shot transfer on state conservation and causal threshold workflows; capacity overflow phrasing highlights out-of-domain threshold semantics. |
| 10 | Phase 9: One-Time Sealed160 & Blind160 Evaluation + Mode Separation | `m15_16_2_9_phase9_sealed_blind` | 25.21 | 12.3 | 1500.0 | Completed frozen one-time Sealed160 and Blind OOD160 evaluation with strict mode separation. |
| 11 | Phase 10: Pure-NumPy INT8/INT4 Edge Export & 1-Core Prlimit | `m15_16_2_9_phase10_numpy_edge` | 32.03 | 122.1 | 1800.0 | Pure-NumPy INT8 and INT4 achieved full edge parity under 256MB prlimit with torch absent from sys.modules. |
