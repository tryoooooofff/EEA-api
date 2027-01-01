# NLA M15.16.2 Architecture Design — ContextualSemanticNetV2 (Fresh Rebuild)

## 1. Fresh-Rebuild Lineage
`M15.16.2` is an independent fresh rebuild initialized over:
- **Backbone**: Verified `S2-12M` (`s2_12m_kaggle_14m_infer_fp16.zip`, `12,564,160` encoder params, `d_model=320`, `7` layers, `5` heads, `ffn=1280`, `RoPE`).
- **Tokenizer**: Verified `s2_bilingual_12k.json` (`12,288` vocab, exact char-offset tracking + 256 byte fallback).
- **Verified Symbolic Executor & Baseline Reference**: `M15.13` `m15_13_semantic_ir.py` (`execute_semantic_ir_sympy`), `m15_13_module_f_backward.py` (`verify_m1513_ir_f1_f2`), and `M15.14` (`Exp1 ABCD`, `Exp2`).
- **Important**: Does NOT claim recovery of missing M15.15 contextual weights or lost M15.16 checkpoints.

## 2. Contextual Encoder & Span Representations (`d_model=320`, `d_span=128`)
1. **Backbone Encoding**: `BilingualTransformerEncoder` produces `seq_h [B, T, 320]` and masked mean `pooled [B, 320]`.
2. **4-Query Cross-Attention Global Pooling**: `4` learned semantic queries `[4, 320]` attend over `seq_h` (`MultiheadAttention`, 4 heads), concatenated with `pooled` and projected to `g_vec [2 * d_span = 256]`.
3. **Numeric Span Grounding (`K` spans)**: Each candidate numeric span (from `scan_rich_numeric_spans`, safe boundary indexing only) pools interior tokens + left/right 2-token context windows (`[3*320 -> 128]`), predicting:
   - `num_role_logits [K, 11]` (`OPERAND`, `CONSTRAINT_BOUND`, `UNIT_FACTOR`, `PERCENTAGE`, `PERCENTAGE_POINT`, `RATE`, `ENTITY_ID`, `DATE_OR_TIME`, `REFERENCE_ID`, `DISTRACTOR`, `HISTORICAL`)
   - `num_type_logits [K, 15]` (`quantity`, `count`, `price`, `measurement`, `percentage`, `rate`, `entity_id`, `date`, `time`, `reference_code`, `distractor`, `intermediate`, ...)
   - `num_flag_logits [K, 4]` (`is_operand`, `is_distractor`, `is_constraint`, `is_identifier`)
   - `num_unit_logits [K, 10]`
4. **Entity & Coreference Binding (`E` spans)**: Pools entity mention spans (`[3*320 -> 128]`), predicting:
   - `ent_num_logits [E, K]` (bilinear entity-number affinity)
   - `ent_coref_logits [E, E]` (bilinear mention-antecedent coreference)
   - `ent_role_logits [E, 4]` (`subject`, `source`, `target`, `other`)
   - `ent_target_logits [E]` (is queried target entity)
   - Entity-aware update fuses attended entity context back into `n_emb`.

## 3. Six-Slot Compositional DAG & Semantic IR Decoder
- `MAX_GOALS = 6` learned goal slot queries `[6, 256]` attend over `[n_emb; e_emb]` and `g_vec`, producing per-slot hidden states `slot_h [6, 256]`:
  - `slot_active_logits [6]` (active goal slot mask)
  - `op_logits [6, 36]` (all `36` `GOAL_OPS`)
  - `dir_logits [6, 2]` (canonical vs `arg_reversed`)
  - `cond_logits [6, 9]` (`COND_TYPES`)
  - `report_logits [6, 2]` (final user-reported output selection)
  - `par_seq_logits [6, 4]` (`single`, `parallel`, `sequential`, `mixed`)
  - `dep_logits [6, 6]` (strictly lower-triangular causal dependency edge logits)
  - Typed pointer heads (`ptr_arg1_logits`, `ptr_arg2_logits`, `ptr_clhs_logits`, `ptr_crhs_logits`) scoring over unified memory `[n_emb (K); res_slots (5); const_slots (5); NONE (1)]` (`@num_i`, `@res_j`, `@const_*`, `NONE`).
- Global heads: `intent_logits [12]`, `clarify_logits [8]`, `goal_cnt_logits [6]`.

## 4. Backbone Unfreezing & Adapter Strategies
Supports all 5 configurable modes in `m15_16_2_model.py`:
- `frozen`: freeze all `S2-12M` layers (`4.58M` head params trainable)
- `top2_unfrozen`: unfreeze top 2 encoder layers + `final_norm`
- `top3_unfrozen`: unfreeze top 3 encoder layers + `final_norm`
- `adapter`: residual bottleneck adapters (`rank=16`) inserted after each of the 7 encoder layers
- `full`: unfreeze all 7 encoder layers + embeddings (`mlm_*` head always frozen/unused)
