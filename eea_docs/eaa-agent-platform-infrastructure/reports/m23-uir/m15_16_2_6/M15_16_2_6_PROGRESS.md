# NLA M15.16.2.6 Live Progress

- **Updated (UTC):** `2026-12-08T09:26:24Z`
- **Total Substantive Active Time:** `21843.59s` (`364.06 min` / target `360–420 min`)
- **Minimum 360m Met:** `True`
- **Completed Phases:** Phase 0, Phase 1, Phase 2, Phase 3, Phase 4, Phase 5, Phase 6, Phase 7, Phase 8
- **Next Action:** Run Phase 9 documentation, SHA256SUMS, artifact_manifest.json, Git commit, Release & clean-directory verification.

| # | Phase | Experiment ID | Active (s) | Findings |
|---:|---|---|---:|---|
| 1 | Phase 0 | `P0_HISTORICAL_AUDIT_AND_NUMPY_REPRO` | 8.8 | SHA256 OK (31+37+66); NumPy INT8 256MB VmHWM=107.05MB, Dev120=0.1917/0.835, Zh80=0.25/0.7968. |
| 2 | Phase 1 | `P1_TRAIN_CAND_D_V2_3SEED` | 1424.1 | {"s43": [0.1833, 0.8069, 3, 0], "s44": [0.175, 0.8157, 2, 0], "s45": [0.1667, 0.8086, 1, 0]} |
| 3 | Phase 1 | `P1_VERIFY_THRESHOLD_SWEEP_AND_STRATEGIES` | 90.9 | {"sweep_T5_dev": {"0.00": [0.1778, 0.8207, 2.3333], "0.10": [0.1778, 0.8207, 2.3333], "0.20": [0.1778, 0.8207, 2.3333], "0.30": [0.1778, 0.8207, 2.3333], "0.35": [0.1778, 0.8207, 2 |
| 4 | Phase 2 | `P2_FULL_3X3_CROSS_SEED_ROBUSTNESS` | 51.6 | {"E_v2_fixed_0.45_T5": {"dev_em": 0.1556, "dev_dEM": 0.0167, "dev_p_em": 0.022, "dev_p_f1": 0.001, "zh_em": 0.1403}, "E_v2_isotonic_0.40": {"dev_em": 0.1509, "dev_dEM": 0.012, "dev |
| 5 | Phase 3 | `P3A_OOF_PROVENANCE_AND_ERROR_TAXONOMY` | 5.8 | Pool diversity={'clean_initial_predictions': 406, 'erroneous_needing_repair': 746, 'unrecoverable_or_missing_info': 108, 'ambiguous_cases': 20}; Dev rare errors={'source_destinatio |
| 6 | Phase 3 | `P3_TRAIN_R1_3SEED` | 1354.1 | {"s43": [0.1583, 0.8255, 1, 1, 0.5], "s44": [0.15, 0.8142, 1, 2, 0.6667], "s45": [0.1833, 0.8288, 4, 1, 0.5862]} |
| 7 | Phase 3 | `P3_TRAIN_R2_3SEED` | 1373.5 | {"s43": [0.1583, 0.8123, 1, 1, 0.6], "s44": [0.1417, 0.8071, 0, 2, 0.6562], "s45": [0.1583, 0.8207, 3, 3, 0.6897]} |
| 8 | Phase 3 | `P3_TRAIN_R3_3SEED` | 1316.7 | {"s43": [0.1583, 0.8123, 1, 1, 0.6], "s44": [0.1417, 0.8071, 0, 2, 0.6562], "s45": [0.1583, 0.8207, 3, 3, 0.6897]} |
| 9 | Phase 3 | `P3_EVAL_RISK_SENSITIVE_3X3` | 57.1 | {"R1_T1_tau0.45": [0.1509, 0.8204, 0.89, 0.6442, 0.0958], "R1_hybrid_tau0.35": [0.1518, 0.8203, 0.89, 0.5853, 0.0931], "R2_T1_tau0.45": [0.1435, 0.8175, 1.22, 0.6585, 0.1139], "R2_ |
| 10 | Phase 4 | `P4A_COMPOSITION_AND_ZH_DIAGNOSIS` | 3.8 | {"zh_fracs": {"train_N80": 0.0, "train_N160": 0.0, "train_N240_prefix": 0.3292, "train_N320_full": 0.4094, "tail_80_240_to_320": 0.65}, "dev_by_lang": {"en": {"n": 73, "mean_len":  |
| 11 | Phase 4 | `P4_TRAIN_S1_prefix_240` | 1113.8 | {"dev_3seed": {"frame_em": 0.1528, "avg_core_f1": 0.8051, "accepted_corrections_ex": 0.6667, "regressed_ex": 1.3333, "net_correction_gain_ex": -0.6667, "net_delta_pp": -0.5567, "co |
| 12 | Phase 4 | `P4_TRAIN_S2_stratified_bilingual_240` | 1088.5 | {"dev_3seed": {"frame_em": 0.1611, "avg_core_f1": 0.8082, "accepted_corrections_ex": 1.6667, "regressed_ex": 1.3333, "net_correction_gain_ex": 0.3333, "net_delta_pp": 0.28, "correc |
| 13 | Phase 4 | `P4_TRAIN_S3_balanced_error_rare_240` | 1041.7 | {"dev_3seed": {"frame_em": 0.1833, "avg_core_f1": 0.8041, "accepted_corrections_ex": 4.0, "regressed_ex": 1.0, "net_correction_gain_ex": 3.0, "net_delta_pp": 2.5, "correction_preci |
| 14 | Phase 4 | `P4_TRAIN_S4_max_zh_exposure_240` | 1042.1 | {"dev_3seed": {"frame_em": 0.1639, "avg_core_f1": 0.8045, "accepted_corrections_ex": 2.0, "regressed_ex": 1.3333, "net_correction_gain_ex": 0.6667, "net_delta_pp": 0.5567, "correct |
| 15 | Phase 4 | `P4B_EVAL_N240_CONTROLLED_SAMPLING` | 16.4 | {"S1_prefix_240": [0.1528, 0.1277, 0.1417], "S2_stratified_bilingual_240": [0.1611, 0.1844, 0.1667], "S3_balanced_error_rare_240": [0.1833, 0.1702, 0.1625], "S4_max_zh_exposure_240 |
| 16 | Phase 5 | `P5A_BUILD_CHALLENGE_V2_BENCHMARK` | 0.1 | {"audited_examples": 165, "audited_fraction": 0.25, "char_mismatch": 0, "tok_roundtrip_fail": 0, "core_span_overlap_err": 0} | overlaps_all_zero=False |
| 17 | Phase 5 | `P5A_BUILD_CHALLENGE_V2_BENCHMARK` | 0.1 | {"audited_examples": 165, "audited_fraction": 0.25, "char_mismatch": 0, "tok_roundtrip_fail": 0, "core_span_overlap_err": 0} | overlaps_all_zero=True |
| 18 | Phase 5 | `P5B_TRAIN_STAGE1_V2_520` | 206.2 | {"s43": [0.275, 0.28], "s44": [0.3167, 0.23], "s45": [0.4167, 0.37]} |
| 19 | Phase 5 | `P5C_BUILD_STRICT_OOF_520` | 1536.1 | {"entity_disjoint_4fold": {"leakage": {"n_folds": 4, "val_coverage": 520, "exact_index_overlap": 0, "entity_overlap_sum_across_folds": 0, "scenario_family_overlap_sum_across_folds" |
| 20 | Phase 5 | `P5D_TRAIN_CAND_D_V3_520_S43` | 782.8 | {"s43": [0.325, 0.31]} |
| 21 | Phase 5 | `P5D_TRAIN_CAND_D_V3_520_S44` | 797.8 | {"s44": [0.2917, 0.32]} |
| 22 | Phase 5 | `P5D_TRAIN_CAND_D_V3_520_S45` | 775.2 | {"s45": [0.325, 0.32]} |
| 23 | Phase 5 | `P5D_TRAIN_CAND_E_V3_520_S43` | 695.2 | {"s43": [0.325, 0.34]} |
| 24 | Phase 5 | `P5D_TRAIN_CAND_E_V3_520_S44` | 695.2 | {"s44": [0.3083, 0.35]} |
| 25 | Phase 5 | `P5D_TRAIN_CAND_E_V3_520_S45` | 686.7 | {"s45": [0.3167, 0.38]} |
| 26 | Phase 5 | `P5E_DEV_SELECTION_3X3` | 94.8 | {"Stage1_v1_M15_16_2_5": {"dev120": [0.1389, 0.796], "zh80": [0.0792, 0.7402], "dev_v2_100": [0.05, 0.6873]}, "Stage1_v2_Train520": {"dev120": [0.3361, 0.9098], "zh80": [0.2042, 0. |
| 27 | Phase 5 | `P5F_ONE_TIME_FROZEN_CHALLENGE_V2_EVAL` | 117.4 | {"sealed_200_v2": {"Stage1_v1_M15_16_2_5": [0.0667, 0.6802], "Stage1_v2_Train520": [0.3467, 0.883], "M15_16_2_5_Cand_E_v2": [0.0783, 0.7079], "M15_16_2_6_Cand_D_v2": [0.0833, 0.714 |
| 28 | Phase 6 | `P6_NUMPY_INT8_EXPORT_AND_3X3_PARITY` | 224.8 | {"summary_3x3": {"dev120": {"pt_em_mean": 0.3148, "np_int8_em_mean": 0.313, "em_mean_diff": -0.0019, "pt_f1_mean": 0.913, "np_int8_f1_mean": 0.9127, "f1_mean_diff": -0.0003, "mean_ |
| 29 | Phase 6 | `P6_NUMPY_INT8_EXPORT_AND_3X3_PARITY` | 221.6 | {"summary_3x3": {"dev120": {"pt_em_mean": 0.3148, "np_int8_em_mean": 0.312, "em_mean_diff": -0.0028, "pt_f1_mean": 0.913, "np_int8_f1_mean": 0.9124, "f1_mean_diff": -0.0005, "mean_ |
| 30 | Phase 7 | `P7_1CORE_EDGE_HARDENING_AND_LEAK_TEST` | 1659.4 | {"all_prlimits_passed": true, "leak_10k_vmhwm_mb": 115.43, "rss_drift_after_warmup_mb": 0.77, "p99_ms": 81.632, "bundle_mb": 58.93} |
| 31 | Phase 8 | `P8A_01B_PRLIMIT_AND_MEMORY_AUDIT` | 20.5 | {"512mb_passes": ["int8_cached_fp32", "fp16_streaming", "int8_streaming", "int4_streaming"], "256mb_passes": []} |
| 32 | Phase 8 | `P8B_01B_LATENCY_FP` | 1079.1 | {"t96_ms": {"fp32": 240.69, "fp16_streaming": 370.59}, "t512_ms": {"fp32": 1368.0, "fp16_streaming": 1390.17}} |
| 33 | Phase 8 | `P8B_01B_LATENCY_QUANT` | 1412.8 | {"t96_ms": {"int8_streaming": 390.58, "int4_streaming": 443.21}, "t512_ms": {"int8_streaming": 1588.53, "int4_streaming": 1388.24}} |
| 34 | Phase 3 | `P3A_OOF_PROVENANCE_AND_ERROR_TAXONOMY` | 5.1 | Pool diversity={'clean_initial_predictions': 406, 'erroneous_needing_repair': 746, 'unrecoverable_or_missing_info': 108, 'ambiguous_cases': 20}; Dev rare errors={'source_destinatio |
| 35 | Phase 3 | `P3_TRAIN_R1_3SEED` | 6.1 | {"s43": [0.1583, 0.8255, 1, 1, 0.5], "s44": [0.15, 0.8142, 1, 2, 0.6667], "s45": [0.1833, 0.8288, 4, 1, 0.5862]} |
| 36 | Phase 7 | `P7B_3X3_INT8_POLICIES_AND_8K_SOAK` | 837.9 | {"int8_3x3_summary": {"det_evidence": {"dev120": {"em_mean": 0.3342, "em_std": 0.0505, "f1_mean": 0.9193, "f1_std": 0.0078, "max_vmhwm_mb": 105.49}, "zh80": {"em_mean": 0.2028, "em |
