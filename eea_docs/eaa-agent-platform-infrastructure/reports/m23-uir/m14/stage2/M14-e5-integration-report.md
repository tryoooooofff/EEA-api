# M14 Stage 2 — Report 7: E5 Structured Intelligence Integration & Exact Character-Offset Bridge

**Date:** 2026-11-29  
**Branch:** `arena/1b8a78a0-eea`  
**Selected Backbone:** `S2-12M` (`checkpoints/s2_12m_cpu_pilot_mlm_simcse-best.pt`, `12.56M` encoder / `16.61M` pretraining params, `S2-12K` tokenizer)  
**Reproduced Frozen E5 Baseline:** `reproduced_e5/E5_CorefCombined-seed43.pt` (`1,665,887` params, `SHA-256: d9c6c8d72d1ee30fd825ad86f45ae47e2b0d47cb142d41ee3805ec0d2f4538b0`)  
**Verification Artifacts:** `artifacts/e5_reproduced_verification.json`, `artifacts/stage6_bridge_verification.json`  
**Implementation:** `e5_integration_bridge.py`, `reproduce_e5_baseline.py`, `stage6_verify_bridge.py`

---

## 1. Executive Summary

Stage 6 cleanly bridges the new modular `12.56M`-parameter Bidirectional Transformer Bilingual Encoder (`S2-12M`, trained with `S2-12K` tokenizer `V=12,288`) into the **100% preserved, 100% frozen E5 Structured Intelligence core** (`E5_CorefCombined`, `V=2,172`) without deleting, rewriting, or mutating any historical E5 module or file in `m13/`, `m13_rel/`, or `m14/`.

Key verified outcomes:
1. **Isolated E5 Baseline Reproduction:** Deterministically reproduced `E5_CorefCombined-seed43.pt` strictly inside `m14/stage2/reproduced_e5/` (zero writes to `m13/` or `m13_rel/`), achieving **`190/205 (92.68%)`** across all 8 frozen E5 historical regression suites (`Phase 5: 54/60`, `Phase 6: 18/18`, `CorefSwap: 10/10`, `Studio 4Q: 4/4`, `Phase 2: 37/38`, `Bench B: 28/30`, `Bench C: 28/30`, `Frozen 15Q: 11/15`) and matching Stage 1's isolated practical diagnostic (`5/8`).
2. **Exact Character-Offset Span Alignment (`0` Index Approximation):** Because `S2-12K` and E5 `T5` produce different token counts on **`143/155 (92.3%)`** real benchmark prompts, naive list-index alignment would silently misalign grounded `<num_k>` slots and clause boundaries. Our exact character-offset overlap matrix `M_align ∈ ℝ^{T_e5 × T_s2}` passed **`155/155` exact E5 token-ID bit-identity**, **`155/155` unit row-sum invariant**, and **`388/388` exact grounded `<num_k>` character-span alignment**.
3. **100% E5 Preservation & Zero Runtime Duplication:** All `19/19` E5 structured modules plus E5's 3-channel query-clause coreference (`use_query_coref=True`) remain intact and strictly frozen (`requires_grad=False`, verified zero gradient in every mode `A0–A4`). Inference delegates 100% to frozen `rel_runtime.run_m13_rel_turn` via exact pre-bound dual alignment, producing full white-box traces (`ProgramIR`, `Verifier`, 4-head attention, aux relation predictions) and **`5/5` bit-identical `A0` runtime parity**.

---

## 2. Isolated Reproduction of `E5_CorefCombined` Baseline

Because `.gitignore` keeps binary `.pt` checkpoints out of Git diffs, `reproduce_e5_baseline.py` (or `train_e5_lowram.py`) reproduces `E5_CorefCombined` inside `m14/stage2/reproduced_e5/`, leaving tracked `m13/` and `m13_rel/` directories untouched; under the updated distribution policy, all trained `.pt` weights (`E8_M13BiAttnCompact-seed29.pt`, `E8_M13BiAttnFlash-seed43.pt`, `E5_CorefCombined-seed43.pt`, `stage7_A3_adapter_replay_seed17.pt`, `E5_MicroCoT-seed43.pt`, and `s2_12m_kaggle_14m_infer_fp16.pt`) are also published to GitHub Releases and fetched automatically via `training/nla/m23-uir/ensure_release_weights.py`.

| Suite | Historical Stage 1 Reference (`E0`) | Reproduced Isolated Baseline (`A0`) | Parity Status |
| :--- | :---: | :---: | :--- |
| **Phase 5 Independent Symbol/Rel (60Q)** | `52/60` (`86.7%`) | **`54/60` (`90.0%`)** | Parity / +2 |
| **Phase 6 Broader Tests (18Q)** | `18/18` (`100.0%`) | **`18/18` (`100.0%`)** | Exact match |
| **CorefSwap Counterfactual (10Q)** | `10/10` (`100.0%`) | **`10/10` (`100.0%`)** | Exact match |
| **Studio Live Queries (4Q)** | `4/4` (`100.0%`) | **`4/4` (`100.0%`)** | Exact match |
| **Phase 2 Symbol Forensics (38Q)** | `37/38` (`97.4%`) | **`37/38` (`97.4%`)** | Exact match |
| **Legacy Bench B Diagnostic (30Q)** | `29/30` (`96.7%`) | **`28/30` (`93.3%`)** | Within 1 item |
| **Legacy Bench C Acceptance (30Q)** | `29/30` (`96.7%`) | **`28/30` (`93.3%`)** | Within 1 item |
| **Legacy Frozen 15Q** | `11/15` (`73.3%`) | **`11/15` (`73.3%`)** | Exact match |
| **Total 8-Suite E5 Regression (205Q)** | `190/205` (`92.7%`) | **`190/205` (`92.7%`)** | **Exact total parity** |
| *Separate Practical Diagnostic 8Q (isolated)* | `5/8` | **`5/8`** | *Exact match (kept separate)* |

Checkpoint metadata: `1,665,887` parameters, `best_dev_loss = 0.0922` (`aux = 0.000`), `6,700,695` bytes, `1,241.2s` CPU training time (`12` epochs, `seed=43`, `22,159` balanced train episodes / `1,235` dev episodes, `0` overlaps with 184 benchmark strings).

---

## 3. Exact Character-Offset Representation Bridge Architecture

```text
Raw Bilingual Input Text s
   ├──► Stage2BilingualTokenizer (S2-12K, V=12,288) ──► s2_ids [B, T_s2], s2_offsets [(cs_j, ce_j)]
   │        └──► BilingualTransformerEncoder (S2-12M, d=320, L=7, H=5, RoPE) ──► H_s2 [B, T_s2, 320], p_s2 [B, 320]
   │
   ├──► encode_e5_with_exact_offsets (E5 T5, V=2,172) ──► e5_ids [B, T_e5], e5_offsets [(es_i, ee_i)],
   │        grounded numbers, rel_adj, slot_kind_ids, rel_flags, num_token_pos
   │
   └──► Exact Character-Offset Overlap Matrix M_align [B, T_e5, T_s2]
            M_align[i, j] = max(0, min(ee_i, ce_j) - max(es_i, cs_j)) / Σ_k overlap(i, k)
            • <bos> -> S2[0], <eos> -> S2[T_s2 - 1]
            • Virtual unit-conversion factor slots (-1, -1) -> uniform pool over non-special S2 tokens
            • Aligned S2 sequence: A_s2 = M_align @ H_s2  ∈ ℝ^{B × T_e5 × 320}
                                   │
                                   ▼
   ┌─────────────────────────────────────────────────────────────────────────┐
   │ RepresentationBridgeAdapter (Modular per Ablation A1 / A2 / A3 / A4)   │
   │  • A1 (projection_only, 123K params): Linear W_seq(320→192), W_ctx     │
   │  • A2/A3/A4 (full_adapter, 1.10M params):                              │
   │      - Linear(320→192) + Pre-LN Bottleneck MLP(192→256→192)            │
   │      - Exact E5 3-channel query-clause coref injection (3→64)          │
   │      - E5 structural tag embedding (<num_0..7>, <pct_tag>, etc.)       │
   │      - 1-layer BiGRU + residual 4-head Self-Attn + 4-head Attn Pool    │
   │      - Matched-entity coref gate (`coref_match_gate`) + unconstrained  │
   │        output projections (`out_seq_head`, `out_ctx_head`) preserving  │
   │        E5's native `seq_out` dynamic range (`std ≈ 8.17`)              │
   └──────────────────────────────┬──────────────────────────────────────────┘
                                  │ (text_ctx [B, 192], seq_out [B, T_e5, 192], attn [B, 4, T_e5])
                                  ▼
   ┌─────────────────────────────────────────────────────────────────────────┐
   │ 100% FROZEN E5 Structured Intelligence Downstream (0 Trainable Params) │
   │  • SpanNumberPointer (extract_span_keys at num_token_pos)              │
   │  • RelationalSlotGraph (slot_kind_ids, rel_adj, rel_flags)             │
   │  • Explicit Relation Heads (pair_rel, slot_role, sym_meaning)          │
   │  • Coupled Dual-Stream Executor (lang_cell, exec_cell, shared_mem_gate,│
   │    failure_fb, action/tool/operand_a/operand_b/goal/done/understand)   │
   │  • Frozen rel_runtime.run_m13_rel_turn + ProgramIR + Verifier          │
   └─────────────────────────────────────────────────────────────────────────┘
```

### Alignment Verification Across All 155 Real Benchmark Prompts (`stage6_bridge_verification.json`)

| Verification Check | Result | Pass |
| :--- | :---: | :---: |
| Benchmark prompts tested (`Phase 5` + `Phase 6` + `CorefSwap` + `Studio` + `Phase 2` + `Stage 2 Fresh 24Q`) | `155` | PASS |
| Exact `token_ids` bit-identity vs frozen `rel_tokenizer.encode_m13_rel` | **`155 / 155 (100.0%)`** | PASS |
| Row-sum unit invariant (`max |Σ_j M_align[i,j] - 1| < 1e-5`) | **`155 / 155 (100.0%)`** | PASS |
| Grounded `<num_k>` exact character-span overlap (`all nonzero cols overlap [g.char_start, g.char_end)`) | **`388 / 388 (100.0%)`** | PASS |
| Prompts where `T_s2 != T_e5` (proving naive index alignment would fail!) | **`143 / 155 (92.3%)`** | Verified |
| Required frozen E5 structured modules present (`19/19` + `use_query_coref`) | **`19 / 19 + Coref`** | PASS |
| `A0` runtime parity (`Stage2E5IntegratedModel(A0)` vs raw `E5_CorefCombined`) | **`5 / 5 (100.0%)`** | PASS |
| Live `A3` white-box rollout trace (`ProgramIR`, `Verifier`, 4-head attention) | **Verified** | PASS |

Illustrative compression/alignment examples from `stage6_bridge_verification.json`:
- English ratio prompt (`"Split 72 coins in the ratio 2:7..."`): `T_e5 = 25`, `T_s2 = 32` (`ratio = 0.781`), `max_row_sum_err = 0.0`, `3` grounded slots aligned with `100%` overlap.
- Chinese ratio prompt (`"把 63 颗珠子按 4:5 的比例分成两份，第一份有多少颗？"`): `T_e5 = 31`, `T_s2 = 27` (`ratio = 1.148`), `max_row_sum_err = 0.0`, `4` grounded slots aligned with `100%` overlap.

---

## 4. Parameter & Gradient Isolation Matrix Across Ablation Modes (`A0–A4`)

Every mode was verified with an active backward pass in `stage6_verify_bridge.py` (`isolation_check_passed = True` across all 5 modes):

| Mode | Total Params | E5 Params (Trainable) | S2-12M Params (Trainable) | Bridge Params (Trainable) | E5 Grad = 0 | S2 Bot Layers Grad = 0 | S2 Top Layer Grad | Bridge Grad |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A0_frozen_e5`** | `1,665,887` | `1,665,887` (`0`) | `0` (`0`) | `0` (`0`) | Yes | Yes | No | No |
| **`A1_proj_only`** | `18,401,119` | `1,665,887` (`0`) | `16,611,968` (`0`) | `123,264` (`123,264`) | **Yes** | **Yes** | No | **Yes** |
| **`A2_proj_adapter`** | `19,376,799` | `1,665,887` (`0`) | `16,611,968` (`0`) | `1,098,944` (`1,098,944`) | **Yes** | **Yes** | No | **Yes** |
| **`A3_adapter_replay`** | `19,376,799` | `1,665,887` (`0`) | `16,611,968` (`0`) | `1,098,944` (`1,098,944`) | **Yes** | **Yes** | No | **Yes** |
| **`A4_controlled_joint`** | `19,376,799` | `1,665,887` (`0`) | `16,611,968` (`5,281,408`*) | `1,098,944` (`1,098,944`) | **Yes** | **Yes** | **Yes** | **Yes** |

*\*In `A4_controlled_joint`, only `s2_encoder.layers[-1]`, `final_norm`, and the untied MLM head (`mlm_dense`, `mlm_norm`, `mlm_decoder`) are unfrozen; all 6 lower Transformer blocks (`layers[0..5]`), token embeddings, and all 19 E5 structured modules remain 100% frozen.*

---

## 5. Stage 6 Verification Conclusion

The Stage 6 integration architecture passes 100% of alignment, E5 module preservation, parameter/gradient isolation, and white-box runtime parity checks. The system refuses to fall back to list-index approximation (`assert self._pending_dual is not None`) and is ready for Stage 7 controlled integration ablations (`A0–A4` + 3-seed stability).
