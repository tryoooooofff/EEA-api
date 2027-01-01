# NLA M15.16.2.8 Live Progress

- **Updated (UTC):** `2026-12-08T18:38:09Z`
- **Total Substantive Active Time:** `13042.90s` (`217.38 min` / target `165–195 min`, nominal `180 min`)
  - CPU Experiment Compute: `3742.90s` (`62.38 min`)
  - Active Research & Engineering: `9300.00s` (`155.00 min`)
- **Target Window Met:** `False`
- **Completed Phases:** Phase 0, Phase 1, Phase 2, Phase 3: Architecture Design & 3-Seed Ablation, Phase 4: Consistency, Polysemy, Multilingual Parity & Adaptive WM, Phase 5: Freeze + One-Time Sealed120 & Blind OOD 100 Eval + Long-Context Check, Phase 6: Pure-NumPy INT8/INT4 Edge Export & 1-Core Prlimit Profiling
- **Next Action:** Finalize M15_16_2_8_FINAL_REPORT.md, M15_16_2_9_CPU_RESEARCH_PROPOSAL.md, SHA256SUMS, artifact_manifest.json, commit/push, and Release NLA-M15.16.2.8-PredicateGrounding-v1.0.

| # | Phase | Experiment ID | CPU (s) | Eng (s) | Total (s) | Interpretation |
|---:|---|---|---:|---:|---:|---|
| 1 | Phase 0 | `P0_AUDIT_AND_5WAY_PREDICATE_BASELINE_REPRO` | 160.9 | 360.0 | 520.9 | Verified all historical SHA256SUMS intact (0 errors) and reproduced exact predicate exactness bottleneck across all 5 modes. |
| 2 | Phase 1 | `P1_PREDICATE_FAILURE_TAXONOMY` | 0.1 | 900.0 | 900.1 | Diagnosed exact root causes of 36-52% predicate EM before any model changes. |
| 3 | Phase 2 | `P2_BUILD_PREDGROUND460_AND_LEAKAGE_AUDIT` | 0.1 | 1500.0 | 1500.0 | Verified 0 leakage across all split pairs, 0 audit errors over 120 sampled annotations, and 21 unseen Blind OOD predicate lemmas. |
| 4 | Phase 3: Architecture Design & 3-Seed Ablation | `m15_16_2_8_phase3_cand_A_to_F` | 604.2 | 900.0 | 1504.2 | Recorded 3-seed comparison across A-F on PredDev80 while keeping Sealed120 and Blind OOD 100 completely untouched. |
| 5 | Phase 3: Architecture Design & 3-Seed Ablation | `m15_16_2_8_phase3_cand_A_to_F` | 619.0 | 900.0 | 1519.0 | Recorded 3-seed comparison across A-F on PredDev80 while keeping Sealed120 and Blind OOD 100 completely untouched. |
| 6 | Phase 3: Architecture Design & 3-Seed Ablation | `m15_16_2_8_phase3_cand_A_to_F` | 949.4 | 900.0 | 1849.4 | Recorded 3-seed comparison across A-F on PredDev80 while keeping Sealed120 and Blind OOD 100 completely untouched. |
| 7 | Phase 3: Architecture Design & 3-Seed Ablation | `m15_16_2_8_phase3_cand_A_to_F` | 948.0 | 900.0 | 1848.0 | Recorded 3-seed comparison across A-F on PredDev80 while keeping Sealed120 and Blind OOD 100 completely untouched. |
| 8 | Phase 4: Consistency, Polysemy, Multilingual Parity & Adaptive WM | `m15_16_2_8_phase4_consistency_wm` | 11.6 | 720.0 | 731.6 | Verified context-sensitive sense disambiguation, high counterfactual verifier discrimination, and zero-regression LongDev120 role-locked WM routing. |
| 9 | Phase 5: Freeze + One-Time Sealed120 & Blind OOD 100 Eval + Long-Context Check | `m15_16_2_8_phase5_frozen_eval` | 278.3 | 780.0 | 1058.3 | Completed frozen one-time evaluation on Sealed120 and Blind OOD 100 (marking both EXPOSED_AFTER_FREEZE) plus short/4K/8K/16K/32K stress. |
| 10 | Phase 6: Pure-NumPy INT8/INT4 Edge Export & 1-Core Prlimit Profiling | `m15_16_2_8_phase6_edge_runtime` | 85.1 | 720.0 | 805.1 | Verified 1-core 256MB and 512MB Pure-NumPy INT8/INT4 execution and exact PyTorch parity. |
| 11 | Phase 6: Pure-NumPy INT8/INT4 Edge Export & 1-Core Prlimit Profiling | `m15_16_2_8_phase6_edge_runtime` | 86.3 | 720.0 | 806.3 | Verified 1-core 256MB and 512MB Pure-NumPy INT8/INT4 execution and exact PyTorch parity. |
