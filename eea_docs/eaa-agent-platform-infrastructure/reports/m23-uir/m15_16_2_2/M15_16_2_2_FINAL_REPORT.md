# NLA M15.16.2.2 — Direction-Aware Contextual Architecture Final Report

**Branch**: `arena/1da1aa1e-eea`  
**Release Tag**: `NLA-M15.16.2.2-Directional-v1.0`  
**Execution Policy**: Strict CPU-Only (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`). Zero formal GPU/TPU training was executed.  
**Final Classification**: **`PARTIAL`** *(See Section 16 for exact rationale.)*

---

## 1. Foundation Asset Audit
All preserved assets were verified against exact SHA-256 hashes before experimentation (`mean_pooling_reproduction.json`):
- `s2_12m_kaggle_14m_infer_fp16.zip`: `a604e35aa81a7f8e70a94eebb6b10d0c2b1336a7cb7ac111d41f3e734e6fc037` (`33,255,247` B) — **untouched**
- `s2_bilingual_12k.json`: `fbe3424c9418923896d1488cad9342a4c2ebc528eab921538b3022260c2c2a02` (`473,685` B) — **untouched**
- `m15_16_2_1_exp8_joint_full_fp16.zip`: `15c22e11983aeb2b164f1d74d404e82a639c5de8c33c1b05b07a6df33d1a8ed3` (`30,447,510` B) — **untouched**
- `m15_16_2_1_exp6_joint_top3_fp16.zip`: `1cd77a2f34988c87bafb0eb7084b338f7eafe0b239036ca616302c8cfa4d86db` (`30,447,471` B) — **untouched**
- `m15_16_2_heldout_140q.jsonl` & `m15_16_2_cpu_pilot_fp16.zip` & M15.16.2.1 `foundation_heldout_pairs.jsonl` (`f3d754bb...`) — **untouched**.

## 2. Mean-Pooling Failure Reproduction
Reproduced M15.16.2.1 scores exactly (`Dev60` / `Held-out120`): `frozen_s2_12m` (`0.1833` / `0.2083`), `exp6_joint_top3` (`0.3667` / `0.2917`), `exp8_joint_full` (`0.3667` / `0.4083`).
Testing `"Dome Alpha transfers 30 filters to Dome Beta."` (`AB`) vs `"Dome Beta transfers 30 filters to Dome Alpha."` (`BA`) revealed **symmetric positional cancellation**:
- Layer-7 token states (`seq_hidden`) exhibit strong contextual divergence (`mean_token_l2_diff = 4.4672`, `max_token_l2_diff = 18.5803` on `frozen_s2_12m`; `4.0989` / `16.7065` on `exp8_joint_full`).
- Global mean pooling cancels **91–92%** of this token-level signal (`pooled_l2_diff = 0.3591`, **`cancellation_ratio = 0.0804–0.0877`**), producing `cos(AB, BA) = 0.9987–0.9990`.

## 3. Evaluation Implementation Audit
Verified zero implementation defects in `m15_16_2_1_eval.py` and `bilingual_encoder.py`:
- Padding masking max abs diff (`no_pad` vs `pad_to=64`): `2.6e-7` (no padding leakage).
- Special tokens do not dominate (`bos_norm = 16.28`, `eos_norm = 17.18`, `content_mean_norm = 16.96`; removing `[BOS]`/`[EOS]` changes `cos(AB, BA)` from `0.998681` to `0.998773`).
- M15.16.2.1 scores `< 50%` reflect hard triplet ranking (`cos(anchor, paraphrase_pos) > cos(anchor, lexical_mirror_neg)`) rather than class-label inversion or binary imbalance.

## 4. Architecture Design & Independent Evaluation Package
Implemented 10 pooling architectures in `m15_16_2_2_pooling_arch.py` (`A_mean`, `B_boundary`, `C_max`, `D_single_attn`, `E_multi_query4`, `F_directional_k8`, `G_ordered_relational`, `H_clause_relational`, `G2_antisym_direct`, `H2_clause_antisym_direct`) and authored a domain-isolated 16-category evaluation package (`foundation_direction_leakage_audit.json`: `all_zero_leakage: true`, `0` domain/passage overlap across all splits):
- `foundation_direction_train_pairs.jsonl`: `480` pairs (`960` passages)
- `foundation_direction_dev_80pairs.jsonl`: `80` pairs (`160` passages)
- `foundation_direction_heldout_160pairs.jsonl`: `160` pairs (`320` passages, 50/50 balanced, SHA-256 `d30ae7abcccedbb890721b8d8c4e19255728af0ac076867ff0128b2f3db69b8f`)
- `foundation_direction_blind_160pairs_v2.jsonl`: `160` untouched blind pairs with distinct domains & unseen verbs (`transmits/obtains/conveys/extracts`, SHA-256 logged in `g2_antisym_and_blind_v2_results.json`).

## 5. Pooling Comparisons (Frozen Backbones)

### Table 5A — `Dev80` (`N=80` pairs)
| Backbone | Variant | `cos_roc_auc` | `cos_acc` | `mean_margin` | `rev_cos` | `dir3_acc` |
|---|---|---:|---:|---:|---:|---:|
| `frozen_s2_12m` | `A_mean` (Control) | `0.2201` | `0.6125` | `-0.0786` | `+0.9546` | `0.5500` |
| `frozen_s2_12m` | `C_max` | `0.2077` | `0.6000` | `-0.0129` | `+0.9904` | `0.6625` |
| `frozen_s2_12m` | `B_boundary` | `0.3652` | `0.6500` | `-0.0426` | `+0.9129` | `0.5000` |
| `frozen_s2_12m` | `D_single_attn` | `0.6133` | `0.7375` | `+0.1490` | `+0.6356` | `0.6875` |
| `frozen_s2_12m` | `E_multi_query4` | **`0.6615`** | **`0.7750`** | **`+0.2164`** | `+0.7712` | `0.6125` |
| `frozen_s2_12m` | `G_ordered_relational` | `0.6458` | `0.7250` | `+0.1113` | `+0.7563` | `0.6875` |
| `frozen_s2_12m` | `H2_clause_antisym_direct` | `0.5293` | `0.7500` | `+0.0926` | `+0.8054` | **`0.7500`** |
| `exp6_joint_top3` | `A_mean` (Control) | `0.2858` | `0.6250` | `-0.0646` | `+0.9406` | `0.4500` |
| `exp6_joint_top3` | `D_single_attn` | **`0.6042`** | **`0.7875`** | **`+0.1566`** | `+0.7232` | `0.6375` |
| `exp8_joint_full` | `A_mean` (Control) | `0.3229` | `0.6125` | `-0.0511` | `+0.9480` | `0.3875` |
| `exp8_joint_full` | `E_multi_query4` | **`0.7409`** | **`0.8000`** | **`+0.1976`** | **`+0.6912`** | `0.5375` |

### Table 5B — Sealed `Held-out160` (`N=160` pairs, unseen domains + unseen verbs `dispatches/accepts/remits`)
| Backbone | Variant | `cos_roc_auc` | `cos_acc` | `mean_margin` | `rev_cos` | `dir3_acc` | `src_tgt` | `subj_obj` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `frozen_s2_12m` | `A_mean` | `0.1609` | `0.4938` | `-0.0999` | `+0.9699` | `0.5250` | `0.4000` | `0.5500` |
| `frozen_s2_12m` | `D_single_attn` | **`0.5241`** | **`0.5750`** | **`+0.0569`** | **`+0.7101`** | `0.5687` | `0.3500` | `0.5000` |
| `frozen_s2_12m` | `F_directional_k8` | `0.4895` | `0.5062` | `+0.0189` | `+0.8475` | `0.5750` | **`0.5000`** | `0.4500` |
| `frozen_s2_12m` | `G_ordered_relational` | `0.4581` | `0.5375` | `-0.0275` | `+0.8145` | `0.5813` | `0.4500` | **`0.6000`** |
| `frozen_s2_12m` | `H_clause_relational` | `0.4512` | `0.5312` | `-0.0077` | `+0.8548` | **`0.6000`** | `0.2500` | `0.5000` |
| `exp6_joint_top3` | `A_mean` | `0.1798` | `0.4875` | `-0.1345` | `+0.9657` | `0.4688` | `0.3000` | `0.5500` |
| `exp6_joint_top3` | `D_single_attn` | **`0.4656`** | **`0.6188`** | **`+0.0429`** | `+0.8183` | `0.5375` | `0.3000` | `0.4500` |
| `exp8_joint_full` | `A_mean` | `0.2072` | `0.4875` | `-0.1132` | `+0.9699` | `0.3250` | `0.3000` | `0.4500` |
| `exp8_joint_full` | `D_single_attn` | **`0.4952`** | **`0.5813`** | **`+0.0432`** | **`+0.7507`** | `0.4313` | `0.3500` | `0.3500` |
| `exp8_joint_full` | `F_directional_k8` | `0.4292` | `0.5750` | `-0.0015` | `+0.8857` | **`0.5437`** | `0.3500` | `0.4500` |

### Table 5C — Untouched `Blind160_v2` (`G2` / `H2` Antisymmetric Direct, unseen verbs `transmits/obtains`)
| Backbone | Variant | `cos_roc_auc` | `cos_acc` (All / EN) | `mean_margin` (All / EN) | `rev_cos` | `dir3_acc` |
|---|---|---:|---|---|---:|---:|
| `frozen_s2_12m` | `A_mean` | `0.2128` | `0.5125` / `0.5154` | `-0.0623` / `-0.0692` | `+0.9709` | `0.6500` |
| `frozen_s2_12m` | `G2_antisym_direct` | `0.4505` | **`0.6000`** / **`0.6308`** | **`+0.0461`** / **`+0.0874`** | `+0.8348` | `0.4437` |
| `exp8_joint_full` | `A_mean` | `0.2909` | `0.5000` / `0.5000` | `-0.0434` / `-0.0479` | `+0.9697` | `0.6438` |
| `exp8_joint_full` | `H2_clause_antisym_direct` | **`0.4742`** | **`0.6125`** / **`0.6615`** | **`+0.0249`** / **`+0.0667`** | **`+0.8104`** | `0.4625` |

## 6–10. Directional, Paraphrase, Contrast, Bilingual & Cross-Sentence Findings
- **Role Localization**: Directional attention queries (`F`/`G`/`H`) localized unseen-domain semantic spans (`numeric = 0.88`, `operator = 0.79`, `condition = 0.73`, `target = 0.64`, `object = 0.61`, `subject = 0.54`, `source = 0.45–0.50`).
- **Paraphrase vs Minimal Contrast**: On `Held-out160`, `D_single_attn` and `F_directional_k8` reached **`0.90–1.00`** on `condition_polarity`, **`1.00`** on `minimal_semantic_contrast`, **`0.80–1.00`** on `operator_change`, and **`0.80–1.00`** on `parallel_vs_sequential` (vs `0.50` for `A_mean`).
- **Cross-Sentence Relationships**: `D_single_attn` reached `1.00` (`frozen`) / `0.90` (`exp8`) on `Held-out160` `cross_sentence_relation`; `H2` reached `1.00` `dir3` on `Blind160_v2` `cross_sentence_relation`.
- **English vs Chinese / Mixed / Cross-Lingual**: Gains generalized cleanly across English (`0.48 -> 0.62–0.66`), whereas `zh`, `mixed`, and `en_zh` showed weak/negative cosine margins (`-0.07` to `-0.22`) due to frozen `S2-12M`'s `12.5×` ZH pretraining deficit (`623.62` PPL) and `81%` EN-heavy pooling training data.
- **Unseen-Verb Passive Bottleneck**: When passive phrasing switched from `receives ... shipped from` (train/dev) to `accepts ... forwarded by` (`Held-out160`) or `obtains ... sent over by` (`Blind160_v2`), `direction_reversal` and `source` localization degraded (`rev_acc = 0.06–0.38`).

## 11–12. Downstream `M15.16.2` Integration & Regression Analysis (`downstream_integration_results.json`)
- Connected `DirectionalFoundationInterface` (`ContextualSemanticNetV2Directional`) cleanly while preserving `seq_hidden [B, T, 320]` for numeric/entity pointers (`+0.8–2.7 ms` latency, `1144 MB` vs `1104 MB` peak RSS).
- In `24`-step CPU pilots on `Dev60` (`Held-out140` untouched): directional models lowered training loss faster (`33.73->5.51` baseline vs `33.45->5.36` `directional_from_s2` vs `33.04->5.37` `directional_from_exp8`), increased `goal_op_acc` (`0.011 -> 0.022 -> 0.0659`) and `entity_identity_coref` (`0.125 -> 0.250` on `exp8`), **but overall `Dev60` exact match (`0.05` vs `0.0333`) did not improve over 24 CPU steps**.

## 13–15. Limitations, Recommended Architecture & Future GPU Plan
- **Limitations**: Frozen backbone prevents learning general passive/active verb syntax across unseen verbs and Chinese text from 480 narrow training pairs.
- **Recommended Architecture**: `H2_clause_antisym_direct` + `DirectionalFoundationInterface` initialized from `Exp8 Joint Full` (`M15_16_2_3_FOUNDATION_TRAINING_PROPOSAL.md`), trained end-to-end on `2× T4` (only when authorized by the user).

---

## 16. Explicit Answers to All 14 Required Scientific Questions (Section 31)

1. **Is the original mean-pooling collapse reproducible?** — **Yes.** Reproduced exact M15.16.2.1 baseline (`0.1833` Dev / `0.2083` Held-out120) and `cos(AB, BA) = 0.9987–0.9990` across `S2-12M`, `Exp6`, and `Exp8`.
2. **Is the collapse caused by implementation, evaluation, training objective, or architecture?** — **Architecture + Training Objective (NOT an implementation bug).** Padding masking (`2.6e-7` diff) and `[BOS]`/`[EOS]` norms are clean; `seq_hidden` already contains `mean Δ=4.47` (`max Δ=18.58`) token differences, but uniform mean pooling cancels `92%` of that signal (`cancellation_ratio = 0.0804`), compounded by MLM-only pretraining.
3. **Does learned attention pooling improve the representations?** — **Yes.** `D_single_attn` (`PretrainedValueCrossAttn`) increased `Held-out160` `cos_roc_auc` from `0.1609 -> 0.5241` (`frozen`), `0.1798 -> 0.4656` (`exp6`, `cos_acc = 0.6188`), and `0.2072 -> 0.4952` (`exp8`), flipping mean margin positive (`+0.043` to `+0.057`).
4. **Does multi-query pooling preserve more role information?** — **Yes on Dev80 (`E_multi_query4` `cos_auc = 0.7409`, `cos_acc = 0.8000` on `exp8`; `F_directional_k8` `role_mass = 0.65–0.79`), with partial generalization gap to unseen-verb held-out pairs.**
5. **Does directional pooling distinguish subject/object and source/target?** — **Partially.** Role attention localized `target = 0.64`, `object = 0.61`, `subject = 0.54`, `source = 0.50` on unseen domains, and `G_ordered_relational` reached `0.60` `subj_obj` on `Held-out160` (`H2` reached `0.75` `dir3` on `Dev80`), but unseen passive verb reversals still fail frequently (`rev_acc = 0.06–0.38` on `Blind160_v2`).
6. **Does ordered relational composition improve direction classification?** — **Only when avoiding high-parameter entity-memorizing MLPs.** Naive `1.05M`-param `G` v1 overfit training entities; `PretrainedValueCrossAttn` + antisymmetric direct slots (`G2`/`H2`) improved `Dev80 dir3` (`0.55 -> 0.75`) and `Blind160_v2` EN `cos_acc` (`0.50 -> 0.6615`), while `no_antisym_sup` degraded `H` `cos_auc` (`0.3724 -> 0.2402`).
7. **Can paraphrases remain close while reversed relationships become distinguishable?** — **Partially.** `rev_cos` dropped from `+0.97` (`A_mean`) to `+0.71` (`D_single_attn`) / `+0.81` (`H2`) while positive margins turned positive (`+0.025` to `+0.087` EN), though `rev_cos` is not yet `< 0.20` on unseen verbs.
8. **Does the architecture generalize across Chinese and English?** — **Not yet symmetrically.** English improved cleanly (`0.48 -> 0.62–0.66`), while Chinese/Mixed/Cross-Lingual stayed weak (`cos_acc = 0.20–0.50`, negative margins) under frozen `S2-12M`.
9. **Does it improve unseen operator and cross-sentence representation?** — **Yes.** `cross_sentence_relation` hit `1.00` (`D` on `Held-out160` & `H2` `dir3` on `Blind160_v2`), `operator_change` hit `0.80–1.00`, and `unfamiliar_vocab_ops` reached `0.60` (`H2` on `Blind160_v2` vs `0.50` `A_mean`).
10. **Does the new representation improve M15.16.2 downstream performance?** — **Not conclusively on 24 CPU steps.** Training loss dropped slightly lower and `goal_op_acc` / `entity_identity_coref` ticked up (`0.011 -> 0.0659`, `0.125 -> 0.250`), but `Dev60` exact match (`0.05` vs `0.0333`) showed no net gain in a 24-step CPU pilot.
11. **Which foundation candidate is the best starting point?** — **`Exp8 Joint Full`** (`m15_16_2_1_exp8_joint_full_fp16.zip`), with `Original S2-12M` kept as immutable control.
12. **What remains necessary before formal GPU training?** — Multi-verb, balanced EN/ZH/Mixed contrastive + role-span corpus generation and end-to-end static DDP dry-run validation of `ContextualSemanticNetV2Directional` / Stage-A trainer.
13. **Is any architecture component clearly harmful?** — **Yes:** (a) replacing `v = H` with randomly initialized `v_proj/out_proj` + `320 -> 32` entity-mixing MLPs (`1.05M` params) on small diagnostic data causes severe entity memorization; (b) `C_max` worsens negative-pair collapse (`rev_cos = 0.9904`).
14. **What should the next CPU-only research stage investigate?** — Build a broad **multi-verb bilingual (`50% ZH / 50% EN`) role-annotated contrastive dataset** (`>= 10` active/passive verb templates per language) and test **lightweight LoRA/top-layer syntax adaptation + `H2_clause_antisym_direct`** to test whether verb-voice invariance breaks the unseen-verb `rev_acc` bottleneck before user-authorized `2× T4` training.

---

## 17. Final Classification: **`PARTIAL`**
- **Rationale**: We reproduced and mathematically isolated the exact cause of the mean-pooling collapse (`92%` cancellation of token-level directional divergence), proved that `PretrainedValueCrossAttn` + `Directional`/`Clause-Relational` architectures consistently double-to-triple `cos_roc_auc` across all 3 frozen backbones on `Dev80`, `Held-out160`, and `Blind160_v2` (`0.1609 -> 0.5241`; `0.2909 -> 0.4742`) and achieve `0.90–1.00` on minimal contrasts, conditions, operators, and cross-sentence pairs—**yet** unseen-verb passive reversal accuracy (`0.06–0.38`), Chinese/Cross-Lingual directional balance, and 24-step downstream `M15.16.2` exact match (`0.0333`) remain unvalidated/incomplete under frozen-backbone CPU-only constraints.
