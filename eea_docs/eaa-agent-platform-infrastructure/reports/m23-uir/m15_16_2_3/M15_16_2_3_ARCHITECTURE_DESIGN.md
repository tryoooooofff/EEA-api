# NLA M15.16.2.3 Architecture Design & Phase 1 Proposal Audit

## 1. Critique of `M15_16_2_3_FOUNDATION_TRAINING_PROPOSAL.md` (Adopt / Revise / Reject)

Before building new architectures, we audited `M15_16_2_3_FOUNDATION_TRAINING_PROPOSAL.md` against our frozen M15.16.2.2 artifacts (`phase1_audit.json`):

### Adopted
1. **Direct Pretrained Token Values (`v = H`, `PretrainedValueCrossAttn`)**: Retained as an explicit design principle and verified via ablation (`R1_role_grounding` `frame_em=0.3083` vs `R1_vproj` `frame_em=0.1583` on Dev).
2. **Three-Encoder Fair Matrix**: Evaluating frozen `S2-12M` (`12.56M` params), `Exp6` (`top-3` fine-tuned), and `Exp8` (`full` fine-tuned) under identical splits and heads.
3. **Balanced Multi-Verb & Multilingual Supervision**: M15.16.2.2's single-verb (`transfers`/`receives`) and 81%-English training set caused lexical memorization; M15.16.2.3 expands to 14 constructions and balanced multi-verb EN/ZH/Mixed coverage.

### Revised
1. **Explicit Role-Centered Span & Frame Grounding Instead of Contrastive-Only Cosine Alignment**: M15.16.2.2's `H2_clause_antisym_direct` only produced implicit query attentions and global cosine similarities, leaving passive voice (`direction_reversal cos_acc=0.0`, `blind_v2 rev_acc=0.26-0.38`) unsolved. We revise the architecture to predict explicit token-level `SOURCE`, `THEME`, `DESTINATION`, and `PREDICATE` spans (`start`, `end`, `inside`, `presence`), frame completeness/uncertainty (`COMPLETE`, `MISSING_SOURCE`, `MISSING_DESTINATION`, `AMBIGUOUS`, `UNRESOLVED_COREF`), polarity, frame type, and antisymmetric relational composition.
2. **Relative-Position Contextualizer (`RelPosSelfAttnLayer`)**: M15.16.2.2's `H2` had no relative-distance positional attention over `seq_hidden` when computing `v`, preventing prepositions (`by`, `from`, `to`, `把`, `被`, `从`, `向`, `由`) from reliably binding to their adjacent noun spans.

### Rejected
1. **Premature `2x T4` Full-Backbone Training**: Rejected per strict CPU-only mandate (`CUDA_VISIBLE_DEVICES=""`, zero accelerator probing) and because architectural role-grounding limits on frozen `S2-12M`/`Exp6`/`Exp8` had not yet been isolated.
2. **Assuming `Exp8` Is Automatically Best**: Rejected until tested empirically; on M15.16.2.3 Dev, `frozen_s2_12m` actually achieved higher exact frame EM (`0.3083`) than `exp8_joint_full` (`0.2333`) and `exp6_joint_top3` (`0.1667`), while `exp6` led on Sealed (`0.3050`) and `pair_auc`.

---

## 2. Role-Centered Grounding Architecture (`m15_16_2_3_arch.py`)

All neural heads sit strictly on top of **frozen** `Stage2BilingualEncoder` (`d_model = 320`, `16,611,968` total encoder params including embeddings; `12.56M` core) on `torch.device("cpu")` and stay strictly under `<= 2,000,000` trainable parameters.

### Model Family Overview
| Model | Trainable Params | Queries | Contextualizer | Span Head | Relational Head |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B1_mean_pool` | `1,171,376` | `0` (mean) | None | Bilinear + inside BIO | Concat `[src, thm, dst]` |
| `B2_single_attn` | `1,377,136` | `1` | None | Bilinear + inside BIO | Concat `[src, thm, dst]` |
| `B3_multi_query4` | `1,378,096` | `4` | None | Bilinear + inside BIO | Concat `[src, thm, dst]` |
| `B4_m16_2_2_F` | `1,070,576` | `8` | None | Bilinear + log-attn prior | Concat `[src, thm, dst]` |
| `B5_m16_2_2_H2` | `1,132,016` | `8` | None | Bilinear + log-attn prior | Antisym `[src-dst, src*dst, thm, prd, cnd]` |
| `R1_role_grounding` | `1,831,158` | `6` | `1L RelPosSelfAttn (4h, d_ff=384, max_rel=24)` + `pos_proj` | `Conv1d(k=3)` + separate `k_start/k_end/k_inside` + log-attn prior | Antisym + detached `p_span` pooling |
| `R2_attn_conv_span` (Diag) | `1,835,961` | `6` | Same as `R1` | `R1` + `Conv1d(1->32, k=5)` over `role_attn` | Same as `R1` |

### Key Design Mechanics of `R1_role_grounding`
1. **Residual-Gated Relative-Position Contextualizer (`RelPosSelfAttnLayer`)**:
   - Computes `seq_in = seq_hidden + 0.15 * pos_proj(pos_ids)`, then applies 4-head self-attention with learned relative-distance bias `[-24, +24]` and residual gates `gate1, gate2` initialized at `0.25` to preserve pretrained bilingual geometry while enabling preposition-to-NP binding.
2. **Role-Conditioned Cross-Attention (`K=6`)**:
   - Learned queries `SOURCE, THEME, DESTINATION, PREDICATE, CONDITION, GLOBAL` attend over `H` using direct `V = H` (`PretrainedValueCrossAttn`), producing `role_attn [B, 6, T]` and `h_roles [B, 6, 320]`.
3. **Token-Level Span Grounding + Semi-Markov Decoding (`decode_best_span`)**:
   - Applies depthwise-grouped `Conv1d(320, 320, k=3, groups=8)` (`H_span`) and projects into separate 128-d `start`, `end`, and `inside` key subspaces with additive `role_attn` log-prior.
   - Predicts role presence (`presence_logits [B, 4]`) so omitted roles (`MISSING_SOURCE`, `MISSING_DESTINATION`, `AMBIGUOUS`, `UNRESOLVED_COREF`) cleanly decode to `None`.
   - At inference, `decode_best_span` maximizes `log_softmax(start)[i] + log_softmax(end)[j] + 0.5 * sum_{k=i..j} logit(inside[k])` over contiguous valid spans (`len <= 12`).
   - Crucially, soft span pooling `p_span` used by downstream `frame_mlp` and `rel_head` is **detached** (`p_span.detach()`) so relational contrastive gradients cannot clip shared-prefix tokens (e.g., dropping `'Dome'` from `'Dome Vega'`) to inflate cosine margin.
4. **Separate Non-Neural Rule Diagnostic (`run_rule_diagnostic`)**:
   - Explicit regex matcher kept strictly isolated from neural metrics (`RULE_DIAGNOSTIC_NON_NEURAL`).
