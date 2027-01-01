# NLA M15.16.2.2 Phase 5 — Relational, Bilingual & Negative-Transfer Evaluation

## 1. Subject/Object & Source/Target Directional Separation
Across `Dev80`, `Held-out160` (disjoint domains + unseen verbs `dispatches/accepts/remits`), and `Blind160_v2` (disjoint domains + unseen verbs `transmits/obtains/conveys`):
- **Original Mean Pooling (`A_mean`)**: Suffers severe symmetric collapse (`cos_roc_auc = 0.1609–0.2072` on `Held-out160`, `0.2128–0.2909` on `Blind160_v2`; `reversal_mean_cos = +0.9657` to `+0.9709`; `mean_margin = -0.0999` to `-0.1345`).
- **Role-Span Attention Localization (`F`, `G`, `H`)**: With masked role-span attention supervision, directional queries reliably localized unseen-domain semantic spans (`numeric = 0.84–0.88`, `operator = 0.73–0.79`, `condition = 0.63–0.73`, `target = 0.54–0.64`, `object = 0.51–0.61`, `subject = 0.44–0.54`, `source = 0.39–0.50` — vs `0.10–0.22` without role supervision in `relational_consistency_results.json`).
- **Direction & Contrast Gains (`Held-out160` & `Blind160_v2`)**:
  - `D_single_attn` (`frozen_s2_12m`): `Held-out160 cos_roc_auc = 0.5241` (`3.25×` `A_mean`'s `0.1609`), `margin = +0.0569`, `rev_cos = +0.7101`, `condition_polarity = 0.90`, `minimal_semantic_contrast = 1.00`, `cross_sentence_relation = 1.00`, `parallel_vs_sequential = 1.00`.
  - `F_directional_k8` (`exp8_joint_full`): `Held-out160 en cos_acc = 0.6154` (`+13.1 pp` over `A_mean`), `parallel_vs_sequential = 1.00`, `operator_change = 1.00`, `condition_polarity = 1.00`, `minimal_semantic_contrast = 1.00`.
  - `H2_clause_antisym_direct` (`exp8_joint_full`): `Blind160_v2 en cos_acc = 0.6615`, `cos_roc_auc = 0.4742` (vs `0.2909` `A_mean`), `margin = +0.0667` on EN, **`cross_sentence_relation dir3 = 1.00`**, `unfamiliar_vocab_ops = 0.60`.

## 2. Where Directional Generalization Still Breaks (Honest Failure Analysis)
1. **Unseen-Verb Passive Role Swapping**: On `Dev80` (same transfer verbs as training), `H2` reached **`dir3 = 0.7500`** (`frozen_s2_12m`). On unseen passive verbs (`accepts ... forwarded by` in `Held-out160` and `obtains ... sent over by` in `Blind160_v2`), `source` localization dropped to `0.39–0.50` and `reversal_direction_acc` dropped to `0.06–0.38`, showing that a small pooling head on a frozen backbone cannot generalize verb-voice syntax across unseen verbs from `480` narrow training pairs.
2. **Chinese, Mixed & Cross-Lingual Asymmetry (`bilingual_direction_results.json`)**:
   - English cosine accuracy improved consistently (`0.48 -> 0.62–0.66`), whereas `zh`, `mixed`, and `en_zh` remained near chance (`cos_acc = 0.20–0.50`, negative margins `-0.07` to `-0.22`).
   - Root cause: (a) `81%` EN vs `19%` ZH/Mixed/EN-ZH in the diagnostic split, and (b) frozen `S2-12M`'s `12.5×` EN-ZH pretraining gap (`val_ppl_zh = 623.62` vs `val_ppl_en = 49.67`).
3. **Negative Transfer / Overfitting Check (`relational_consistency_results.json`)**:
   - Unregularized high-parameter role projections (`G_ordered_relational` v1 with `1.05M` MLP params) memorized training entities (`Oven North`) and degraded on unseen domains (`cos_auc` dropped below `D_single_attn`). Removing the `320 -> 32` random bottleneck (`G2`/`H2`) fixed entity overfitting on EN (`0.63–0.66`).
   - Removing antisymmetric consistency (`no_antisym_sup`) hurt `H_clause_relational` (`cos_auc: 0.3724 -> 0.2402` on `frozen_s2_12m`); removing role-span attention supervision collapsed `role_mass` (`0.75 -> 0.16`).
