# NLA M15.16.2.2 Architecture Design — Direction-Aware Contextual Pooling & Relational Composition

## 1. Architectural Motivation (Verified in Phase 1)
Phase 1 proved that `S2-12M`'s Layer-7 contextual states (`seq_hidden [B, T, 320]`) already encode substantial positional and role divergence between `"A transfers 30 filters to B"` and `"B transfers 30 filters to A"` (`mean_token_l2_diff = 4.4672`, `max_token_l2_diff = 18.5803`), but uniform global mean pooling cancels **92%** of that signal (`cancellation_ratio = 0.0804`), producing `cos = 0.9987`.

## 2. Evaluated Pooling Family (`m15_16_2_2_pooling_arch.py`)
All new pooling architectures consume the **frozen** backbone output `seq_hidden [B, T, 320]` and `attention_mask [B, T]` (leaving `BilingualTransformerEncoder` weights unmodified in primary ablations):

| Variant | Mechanism | Parameters | Output & Role Interface |
|---|---|---:|---|
| **A. Mean Pooling** | `sum(H * mask) / sum(mask)` | `0` | `[B, 320]` control |
| **B. Boundary (`[BOS]`/`[EOS]`)** | `proj([h_bos; h_eos])` | `~205K` | Tests boundary summary capacity |
| **C. Max Pooling** | `max_t(H)` over valid tokens | `0` | Tests peak feature preservation |
| **D. Single-Query Attention** | 1 learned query cross-attending over `H` | `~205K` | `[B, 320]` weighted summary |
| **E. Multi-Query (`K=4`)** | 4 unordered learned queries cross-attending over `H` + projection | `~310K` | `[B, 320]` multi-aspect summary |
| **F. Directional Multi-Query (`K=8`)** | 8 role-conditioned queries (`subject, object, source, target, operator, condition, numeric, global`) via 5-head (`64d`) attention over `H` | `~515K` | Exposes `[B, 8, 320]` role vectors + attention maps + `[B, 320]` |
| **G. Directional + Ordered Relational Composition** | Combines F's role vectors via explicit **anti-symmetric ordered tuples**: `r_so = [h_s; h_p; h_o; h_s - h_o; h_s * h_o; h_g]` and `r_st = [h_src; h_p; h_tgt; h_src - h_tgt; h_src * h_tgt; h_cond]` -> gated projection to `[B, 320]` + pairwise direction head | `~1.05M` | Preserves sign flip under `s<->o` / `src<->tgt` while keeping active<->passive paraphrases aligned |
| **H. Clause-Aware + Ordered Relational** | Segments `seq_hidden` into clause windows (comma/semicolon/period/conjunction boundaries, max 4 clauses), applies 2-layer cross-clause attention + G | `~1.35M` | Exposes clause states + role vectors + ordered relational vector + token states |

## 3. Role-Conditioned & Relational Consistency Supervision
1. **Role-Span Attention Supervision (Masked)**: When gold span token indices exist for a role `r in {subject, object, source, target, operator, condition, numeric}`, compute cross-entropy / KL between the role query's attention distribution `alpha_r [B, T]` and the gold span indicator distribution; mask loss to `0` when role `r` is N/A.
2. **Direction-Aware Pairwise Contrastive + Margin Loss**:
   - Equivalent / same-direction paraphrases (`label_equiv = 1`) -> maximize `cos(z_a, z_b) >= 0.75`.
   - Reversed-direction or minimal-contrast pairs (`label_equiv = 0`) -> push `cos(z_a, z_b) <= 0.15` (breaking the `0.999` collapse!).
3. **Explicit Pairwise Direction Classification**:
   - Feed `[z_a; z_b; z_a - z_b; z_a * z_b]` into a 3-way classifier predicting **`{same_direction_equiv, reversed_direction, non_directional_contrast}`** — directly verifying direction classification rather than relying on cosine distance alone.
4. **Relational Antisymmetry Consistency**:
   - For explicit reversal `(A->B, B->A)`, enforce `r_st(A->B)` and `r_st(B->A)` to diverge along the difference term `(h_src - h_tgt)` while `(h_src + h_tgt)` stays invariant.

## 4. Downstream `M15.16.2` Integration Interface
`DirectionalFoundationInterface` exposes a clean dictionary alongside preserved token-level `seq_hidden [B, T, 320]` (required by `M15.16.2`'s numeric & entity pointers):
- `global_repr [B, D]`, `role_vectors [B, 8, D]` (`subject, object, source, target, operator, condition, numeric, global`), `ordered_relational [B, D]`, `clause_reprs [B, C, D]`, `seq_hidden [B, T, D]`, and `role_attn [B, 8, T]`.
