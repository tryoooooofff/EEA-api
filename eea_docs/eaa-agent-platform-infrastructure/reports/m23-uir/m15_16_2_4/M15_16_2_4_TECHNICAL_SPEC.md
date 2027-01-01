# NLA M15.16.2.4 Technical Specification — Boundary Grounding & Compressed Recurrent Working Memory (CPU-Only)

## 1. System Constraints & Hardware Profile
- **Execution Mode**: Strict CPU-only (`CUDA_VISIBLE_DEVICES=""`, `torch.set_num_threads(2)`, zero accelerator probing).
- **Hardware**: 2 vCPU Intel Xeon @ 2.60GHz, 3.8 GiB RAM, no swap.
- **Parameter Budgets (Trainable)**:
  - Stage-1 `B_biaffine_span`: **1,773,554** params (`<= 2M` cap) on frozen `S2-12M` / `Exp6`.
  - Stage-1 `B_crf_bio`: **1,773,122** params (`<= 2M` cap).
  - Stage-2 `RecurrentWMController`: **1,440,025** params (`compressed_wm_retrieval` / `full_history`), **1,255,705** (`compressed_wm` / `no_retrieval`), **1,058,137** (`no_latent_state`).

## 2. Stage-1 Boundary Grounding (`m15_16_2_4_boundary.py`)
- **Problem Diagnosed in M15.16.2.3**: `R1_role_grounding` (`0.3083` Dev120 EM) clipped 1–2 trailing BPE subwords on `60/120` Dev examples because start/end logits were decoded independently without joint span-pair coupling.
- **`B_biaffine_span` Architecture**:
  - `RelPosSelfAttnLayer` (`d_model=320, n_heads=4, max_rel=24`) + depthwise `boundary_conv(k=3, groups=8)`.
  - Factored `128-d` role-conditioned start/end queries (`q_s, q_e`) and token keys (`k_s, k_e`), plus per-role bilinear interaction tensor `biaffine_U ∈ R^{4 × 128 × 128}`:
    `M[b, r, s, e] = (k_s[b, s]ᵀ U_r k_e[b, e]) / sqrt(128) + start_logits[b, r, s] + end_logits[b, r, e]`
  - Joint 2D cross-entropy over valid upper-triangular spans `(e >= s, e - s < 12)` + presence/status/polarity/frame-type losses.
- **`B_crf_bio` Negative Control**:
  - 13-tag BIO-E (`O` + `B/I/E` × 4 roles) linear-chain CRF with vectorized exact Viterbi decoding.

## 3. Structured Working Memory Schema & Recurrent Controller (`m15_16_2_4_wm_arch.py`)
- **Compact Structured Schema (`WorkingMemoryState`)**:
  - Compact keys (`s`, `r`, `v`, `n`, `x`, `e`, `h`) serialized with `separators=(",", ":")` so an empty state fits under `~75` BPE tokens (`< 128` minimum budget).
  - Explicit `RoleSlot(tok_span, text, confidence, verified, source_preserved)`, `contradictions`, `retracted_spans`, `evicted_count`, and bounded `compressed_notes`.
  - **Budget Enforcement (`enforce_budget`)**: Iteratively evicts oldest `compressed_notes`, `retracted_spans`, and `contradictions` until BPE token count `<= token_budget` (`128 / 256 / 512`), separating serialized JSON size from Python/tensor structured RAM (`tracemalloc` + tensor bytes).
- **Recurrent Loop (`forward_recurrent`, `n_iters ∈ {1,2,4,8,16,32}`)**:
  1. **Slot Extraction**: Soft/hard span pooling (`use_span_preserve` averages exact `H_span[s:e+1]` vs soft marginal weights) + structural conflict flags (`SRC∩DST`, `SRC∩THM`, `DST∩THM`, `COMPLETE`-with-missing-role).
  2. **Memory Strategy**:
     - `full_history`: Stores every step vector `mem_vec` and cross-attends over `[1..it]` (`O(T_iter)` RAM & serialized JSON growth).
     - `compressed_wm`: Rolling EMA summary of size `1` (`O(1)` bounded latent history).
     - `compressed_wm_retrieval`: Rolling `O(1)` compressed WM + cross-attention retrieval over original frozen `H_span` (`ret_q`, `ret_k`).
  3. **Verify-Before-Update & Adaptive Stopping**:
     - `verify_prob` + `conflicts` form slot protection `protect = clamp(verify_prob * (1 - conflicts), 0, 0.95)`, damping `rev_gate *= (1 - protect)` so verified slots are not overwritten.
     - Explicit `RETRACT` masks conflicting/low-confidence spans in `retract_mask` before `REVISE` computes a factored `96-d` biaffine delta `delta_2d`.
     - Halts early when `stop_prob >= 0.55 & verify_prob >= 0.65 & max(conflicts) < 0.5`.

## 4. Zero-Leakage Challenge Suite (`m15_16_2_4_challenge.py`)
- `data/challenge_60.jsonl`: **60** examples across 6 diagnostic cohorts (`10` each):
  1. `correctable_passive_recipient`
  2. `missing_information`
  3. `contradictory_evidence`
  4. `distractor_heavy`
  5. `long_dependency`
  6. `cross_lingual_mixed_boundary`
- Verified **0 text overlap** and **0 entity overlap** against `train_480`, `dev_120`, `sealed_heldout_200`, and `blind_ood_160`.
