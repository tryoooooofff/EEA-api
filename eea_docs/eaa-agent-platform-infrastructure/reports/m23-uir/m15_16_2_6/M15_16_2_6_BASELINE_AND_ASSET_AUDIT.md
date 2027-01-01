# NLA M15.16.2.6 Phase 0 — Historical Asset, Statistical Unit & Baseline Audit

- **Starting Commit:** `e4e5a9b7c989c08704c9a677b56eb218e85bebca`
- **Protected Manifest Verification:** `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_3/SHA256SUMS` (31 OK, 0 fail, 0 missing), `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_4/SHA256SUMS` (37 OK, 0 fail, 0 missing), `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_5/SHA256SUMS` (66 OK, 0 fail, 0 missing)

## 1. Pure-NumPy INT8 Baseline Reproduction (1 Core, `prlimit --as=256M --data=256M`)
- `torch_loaded_in_sys_modules`: `False`
- `VmHWM` / `ru_maxrss`: `107.05 MB` / `107.05 MB` (`VmSize = 209.73 MB`)
- `Dev120`: EM `0.1917`, Core F1 `0.835` (`40.656 ms/ex`)
- `ZhChallenge80`: EM `0.25`, Core F1 `0.7968` (`38.508 ms/ex`)

## 2. Statistical Unit Audit of M15.16.2.5 Phase 8 (`p=0.003` & `p=0.010`)
p=0.003 (Sealed200 EM +4.50pp) and p=0.010 (Blind160 F1 +0.0218) use example-level paired bootstrap (N=200 / N=160, 2000 resamples) comparing Stage-1 3-seed mean (s43/s44/s45) against Cand E_v2 3-seed mean ALL initialized from Stage-1 s43 only. Paired directly against Stage-1 s43 (actual init), Cand E_v2 3-seed EM delta is +2.00pp (p=0.080) on Sealed200 and +2.08pp (p=0.007) on Blind160; F1 deltas are +0.0165 (p=0.009) and +0.0231 (p=0.002). Hence M15.16.2.6 Phase 2 must evaluate the full 3x3 Stage-1 x Controller matrix.

## 3. Secondary M15.16.2.5 Local/Gitignored Artifact Inventory
| File | Bytes | SHA-256 (prefix) | Classification | Reproduction Path |
|---|---:|---|---|---|
| `abl_1_no_retrieval.pt` | 6916413 | `160c7182ab900540...` | reproducible_non_canonical_ablation | m15_16_2_5_phase4_ablations_and_eval.py (abl_5_no_raw_seq_bridge is superseded by canonical cand_E_v2_adaptive_s43.pt) |
| `abl_2_no_verify.pt` | 7358562 | `bbb5b814e3dda931...` | reproducible_non_canonical_ablation | m15_16_2_5_phase4_ablations_and_eval.py (abl_5_no_raw_seq_bridge is superseded by canonical cand_E_v2_adaptive_s43.pt) |
| `abl_3_no_role_targeting.pt` | 7359210 | `805a7175d60a33ea...` | reproducible_non_canonical_ablation | m15_16_2_5_phase4_ablations_and_eval.py (abl_5_no_raw_seq_bridge is superseded by canonical cand_E_v2_adaptive_s43.pt) |
| `abl_4_no_boundary_refine.pt` | 7359283 | `c15b3cd8230bd7e0...` | reproducible_non_canonical_ablation | m15_16_2_5_phase4_ablations_and_eval.py (abl_5_no_raw_seq_bridge is superseded by canonical cand_E_v2_adaptive_s43.pt) |
| `abl_5_no_raw_seq_bridge.pt` | 7359210 | `ee9b1ccd4f34ee04...` | reproducible_non_canonical_ablation | m15_16_2_5_phase4_ablations_and_eval.py (abl_5_no_raw_seq_bridge is superseded by canonical cand_E_v2_adaptive_s43.pt) |
| `abl_6_no_adaptive_stop.pt` | 7359137 | `892eed47b0152bc4...` | reproducible_non_canonical_ablation | m15_16_2_5_phase4_ablations_and_eval.py (abl_5_no_raw_seq_bridge is superseded by canonical cand_E_v2_adaptive_s43.pt) |
| `abl_7_no_latent_state.pt` | 6027522 | `6875c31394a3d71d...` | reproducible_non_canonical_ablation | m15_16_2_5_phase4_ablations_and_eval.py (abl_5_no_raw_seq_bridge is superseded by canonical cand_E_v2_adaptive_s43.pt) |
| `abl_8_random_oof_only.pt` | 7358808 | `f0f70b92f5279871...` | reproducible_non_canonical_ablation | m15_16_2_5_phase4_ablations_and_eval.py (abl_5_no_raw_seq_bridge is superseded by canonical cand_E_v2_adaptive_s43.pt) |
| `abl_9_in_sample_only.pt` | 7358671 | `da3bab650461c269...` | reproducible_non_canonical_ablation | m15_16_2_5_phase4_ablations_and_eval.py (abl_5_no_raw_seq_bridge is superseded by canonical cand_E_v2_adaptive_s43.pt) |
| `cand_E_adaptive_calibrated_s43.pt` | 7359529 | `eb5ba7fc70309f36...` | reproducible_superseded_v1_controller | m15_16_2_5_phase3_train_candidates.py (E_v1 with use_raw_seq_bridge=True, superseded by E_v2) |
| `cand_E_adaptive_calibrated_s44.pt` | 7359529 | `ad037a3d02e56ab4...` | reproducible_superseded_v1_controller | m15_16_2_5_phase3_train_candidates.py (E_v1 with use_raw_seq_bridge=True, superseded by E_v2) |
| `cand_E_adaptive_calibrated_s45.pt` | 7359529 | `cdc930fe00e08a29...` | reproducible_superseded_v1_controller | m15_16_2_5_phase3_train_candidates.py (E_v1 with use_raw_seq_bridge=True, superseded by E_v2) |
| `cand_E_v2_edge_fp16.npz` | 28970277 | `0901a4c624e9cf33...` | deterministic_derived_fp16_export | m15_16_2_5_numpy_edge_infer.py --export (derived from frozen S2-12M + stage1_s43 + cand_E_v2_s44) |
