# NLA M15.16.2.7 Live Progress

- **Updated (UTC):** `2026-12-08T16:33:21Z`
- **Total Substantive Active Time:** `21893.09s` (`364.88 min` / target `360–420 min`)
- **Minimum 360m Met:** `True`
- **Completed Phases:** Phase 0, Phase 1, Phase 2, Phase 3, Phase 4, Phase 5, Phase 6
- **Next Action:** Commit/push to branch, create GitHub Release NLA-M15.16.2.7-LongContextEdge-v1.0, and verify clean-directory recovery.

| # | Phase | Experiment ID | Active (s) | Interpretation |
|---:|---|---|---:|---|
| 1 | Phase 0 | `P0_AUDIT_REPRO_AND_S2_SCALING` | 56.6 | All historical assets verified intact; M15.16.2.6 NumPy INT8 & PyTorch 3x3 baselines reproduced; 0.1B M15.16.2.6 confirmed resource-proxy-only; unchunked S2-12M scaling profiled. |
| 2 | Phase 1 | `P1A_BUILD_LONG_CONTEXT_680_BENCHMARK` | 5.2 | Built 680 examples + 8 32K stress examples; all_overlaps_zero=False; 25% audit errors=0. |
| 3 | Phase 1 | `P1A_BUILD_LONG_CONTEXT_680_BENCHMARK` | 5.1 | Built 680 examples + 8 32K stress examples; all_overlaps_zero=True; 25% audit errors=0. |
| 4 | Phase 1 | `P1B_BUILD_LONG_EVIDENCE_CACHES` | 501.9 | Chunked EvidenceStore caches built cleanly for Train200 and Dev120. |
| 5 | Phase 1 | `P1C_TRAIN_LEARNED_RETRIEVER_3SEED` | 21.7 | LearnedEvidenceRetriever trained across 3 seeds and verified on Dev120. |
| 6 | Phase 1 | `P1D_EXPLORATORY_SCRATCH_GROUNDER` | 1200.0 | Diagnostic training uncovered why distractor tags collided on substring op_id and why Stage1_v2 warm-start is needed. |
| 7 | Phase 1 | `P1C_TRAIN_LEARNED_RETRIEVER_3SEED` | 22.5 | LearnedEvidenceRetriever trained across 3 seeds and verified on Dev120. |
| 8 | Phase 1 | `P1D_TRAIN_LONG_CONTROLLERS_WARMSTART_3SEED` | 750.6 | Trained 6 warm-started long-context recurrent controllers (3 seeds x latent/explicit) on Train200 with frozen S2-12M. |
| 9 | Phase 1 | `P1D_TRAIN_LONG_CONTROLLERS_WARMSTART_3SEED` | 1349.7 | Trained 6 warm-started long-context recurrent controllers (3 seeds x latent/explicit) on Train200 with frozen S2-12M. |
| 10 | Phase 2 | `P2A_CHUNK_SWEEP_AND_RETRIEVAL_DIAGNOSTIC` | 559.5 | Chunk size 512 minimizes encoding latency (1595ms vs 2312ms at 256 and 2665ms at 2048); hybrid/learned retrieval reaches 0.9833 R@3 / 1.000 retention vs 0.5840 recency; unbounded h |
| 11 | Phase 2 | `P2B_CHUNK_RETRIEVAL_AND_5ABLATIONS` | 713.6 | Latent-only without structured provenance collapses (0.4431 F1 vs 0.7837 F1); bounded WM+Evidence matches unbounded history (0.7837 F1) with 2,059x less memory (2.1KB vs 4.4MB). |
| 12 | Phase 2 | `P2_LONG_SCALING_MEMORY_AND_7RETRIEVAL` | 716.1 | Completed Phase 2 scaling, chunking, retrieval, WM budget, and 5-ablation evaluations. |
| 13 | Phase 3 | `P3_ARCH_A_TO_E_DEPTH_1_TO_32_AND_DEV_TRACKS` | 201.9 | Completed Phase 3 architectural, recurrent depth, 4-way separation, and Chinese diagnosis experiments on Dev120. |
| 14 | Phase 4 | `P4_ONE_TIME_FROZEN_SEALED_BLIND_EVAL` | 617.4 | Completed one-time frozen evaluation on Sealed200 and Blind160 with all 4 tracks strictly separated. |
| 15 | Phase 5 | `P5A1_NUMPY_EXPORT_PRLIMIT_MATRIX_AND_PARITY` | 852.7 | Verified 1-core prlimit matrix and FP16/INT8/INT4 decision parity. |
| 16 | Phase 5 | `P5A2_FULL_DEV120_AND_32K_EDGE_256MB` | 1199.1 | Verified full Dev120 and 32K stress under strict 256MB RAM and 1-core CPU limits. |
| 17 | Phase 5 | `P5B_01B_CHUNKED_PROXY_AND_240X_SOAK` | 1390.4 | Quantified exact 0.1B 256MB/384MB boundaries and verified 240-doc leak-free edge soak. |
| 18 | Phase 3 | `D1_ZH_CURRICULUM_REBALANCE_AND_CHUNK_OVERLAP` | 1086.6 | Quantified curriculum rebalancing effect on Chinese vs English long-context grounding and chunk overlap overhead. |
| 19 | Phase 3 | `D2_ADVERSARIAL_NEEDLE_AND_BUDGET_STRESS` | 502.5 | Quantified needle-in-haystack position invariance, near-miss collision robustness, and retrieval top-K/snippet-length scaling. |
| 20 | Phase 3 | `D3_RECURRENT_STEP_DAMPING_AND_PARETO_GRID` | 328.4 | Verified whether step-damping and threshold calibration rescue multi-step recurrent stability out to 32 iterations. |
| 21 | Phase 5 | `D4A_240X_INT8_STREAMING_SOAK_256MB` | 1254.6 | Verified streaming INT8 passes 240-doc soak strictly inside 256MB prlimit. |
| 22 | Phase 5 | `D4B_240X_INT8_384MB_AND_32K_ZH_REBAL` | 1224.7 | Confirmed 384MB cached INT8 soak passes leak-free and 32K zh_rebal runs cleanly under 256MB. |
| 23 | Phase 5 | `D4C_ZH_REBAL_NUMPY_EDGE_256MB_43_44` | 1731.5 | Verified pure-NumPy INT8/INT4 parity and 256MB edge robustness across seeds. |
| 24 | Phase 5 | `D4C_ZH_REBAL_NUMPY_EDGE_256MB_45` | 850.5 | Verified pure-NumPy INT8/INT4 parity and 256MB edge robustness across seeds. |
| 25 | Phase 4 | `D5A_FROZEN_REBAL_SEALED_BLIND_AND_TAXONOMY` | 186.0 | Confirmed zero-leakage transfer of Chinese-rebalanced controller to Sealed200 and Blind160. |
| 26 | Phase 5 | `D5B_BLIND160_NUMPY_INT4_256MB` | 596.0 | Confirmed zero-leakage Pure-NumPy INT4 edge transfer on full Blind160 under 256MB. |
| 27 | Phase 5 | `D6A_01B_REAL_4K_8K_STREAMING` | 127.0 | Empirically proved flat O(1) peak memory across 4K and 8K token streams for the 0.1B architecture proxy. |
| 28 | Phase 5 | `D6B_NUMPY_ADAPTIVE_ITER_BENCHMARK` | 1152.0 | Confirmed adaptive early-stop works identically in Pure-NumPy INT8/INT4 under 256MB RAM. |
| 29 | Phase 5 | `D7A_SEALED200_NUMPY_INT4_256MB` | 740.0 | Confirmed full Sealed200 Pure-NumPy INT4 edge execution inside 256MB. |
| 30 | Phase 5 | `D7B_BLIND160_NUMPY_INT8_STREAM_256MB` | 861.3 | Confirmed full Blind160 Pure-NumPy INT8 streaming execution under 256MB. |
| 31 | Phase 5 | `D7C_SEALED200_NUMPY_INT8_STREAM_256MB` | 1083.1 | Completed 100% Pure-NumPy 256MB validation across Dev120, Sealed200, and Blind160 (480 held-out examples). |
| 32 | Phase 6 | `P6_FINAL_REPORTS_MANIFEST_AND_HASH_AUDIT` | 5.0 | All M15.16.2.7 reports, checksums, and historical integrity checks verified. |
