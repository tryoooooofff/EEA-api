# M15.16.2.8 Predicate Failure Taxonomy (Pre-Intervention Baseline Audit)

> Audited on `zh_rebal` (`s44`) predictions across `Dev120` (`n=120`) plus exposed historical diagnostics `Sealed200` (`n=200`) and `Blind160` (`n=160`) before making any model changes.

## 1. Error Category Distribution Across 480 Historical Examples

| Split | Predicate EM | `EXACT_MATCH` | `A_SPAN` | `B_IDENTITY` | `C_SENSE/CTX` | `D_ARG_STRUCT` | `E_CROSS_LING` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Dev120` | 0.5250 | 24 | 24 | 5 | 11 | 39 | 17 |
| `Sealed200_EXPOSED_DIAGNOSTIC` | 0.4800 | 45 | 27 | 20 | 18 | 51 | 39 |
| `Blind160_EXPOSED_DIAGNOSTIC` | 0.3688 | 21 | 15 | 27 | 11 | 38 | 48 |

## 2. Top Subcategories & Root Causes

1. **Left-Context / Preceding-NP Bleed (`A_PREDICATE_SPAN`):** `biaffine_mat` predicate start pointers routinely bleed leftward into the trailing noun of `source` or clause markers (e.g., `'where Magnet Freight Annex hands'`, `'Repair Bay hands'`, `'Apron shunts'`, `'铁木侧线场专递'`).
2. **Chinese Multi-Character Clipping & Direction-Prep Substitution (`E_CROSS_LINGUAL`):** `S2-12M`'s `12K` tokenizer splits 2-char Chinese predicates (`'递送' -> '送'`, `'运抵' -> '抵'`, `'换装' -> '换'`), and the head frequently picks directional prepositions (`'发往'`, `'给'`) instead of the action verb.
3. **Unseen Surface Verb Collapse (`B_PREDICATE_IDENTITY`):** On `Blind160` (unseen verbs `shunts`, `steers`, `分派`, `运抵`, `换装`, `调车`), `predicate_em` drops to `0.4188` because the baseline head memorized training verb surface tokens rather than learning contextual verb+argument cues.
4. **Role Binding Failure Even When Predicate Is Exact (`D_PREDICATE_ARGUMENT_STRUCTURE`):** Even when the predicate span is 100% exact, `23` examples on `Dev120` and `25` on `Blind160` fail `source`/`theme`/`destination` argument assignment.
5. **Current Adaptive Loop Effect on Predicates (`Dev120`):** Single-pass `Stage1` (`0.5250`) vs adaptive (`0.5250`): `0` fixed, `0` regressed—proving the current loop lacks a predicate-specific span/consistency objective.

## 3. Concrete Observed Failure Examples (`Dev120` & `Blind160`)

| Split | Language | Category | Gold Predicate | Pred Predicate | First Failure Point |
|---|---|---|---|---|---|
| `Dev120` | `en` | `D_PREDICATE_ARGUMENT_STRUCTURE` | `delivers` | `delivers` | `argument_role_binding(wrong_source_assignment)` |
| `Dev120` | `en` | `D_PREDICATE_ARGUMENT_STRUCTURE` | `consigns` | `consigns` | `argument_role_binding(wrong_source_assignment)` |
| `Dev120` | `en` | `C_PREDICATE_SENSE_OR_CONTEXT` | `hands` | `releas` | `context_clause_selection_or_sense` |
| `Dev120` | `zh` | `C_PREDICATE_SENSE_OR_CONTEXT` | `专递` | `完成称` | `contextual_predicate_disambiguation` |
| `Dev120` | `en` | `A_PREDICATE_SPAN` | `hands` | `where Magnet Freight Annex hands` | `span_start_bleed_into_preceding_np` |
| `Dev120` | `zh` | `A_PREDICATE_SPAN` | `专送` | `认从磁力货运厅专送` | `span_start_bleed_into_preceding_entity_or_prep` |
| `Dev120` | `zh` | `E_CROSS_LINGUAL` | `递送` | `送` | `zh_tokenizer_split_or_span_start_clip` |
| `Dev120` | `zh` | `E_CROSS_LINGUAL` | `递送` | `送` | `zh_tokenizer_split_or_span_start_clip` |
| `Dev120` | `en` | `B_PREDICATE_IDENTITY` | `transships` | `confirmation` | `verb_vs_status_cue_confusion` |
| `Dev120` | `en` | `B_PREDICATE_IDENTITY` | `hands` | `probes` | `biaffine_predicate_query_drift_to_theme` |
| `Blind160_EXPOSED_DIAGNOSTIC` | `en` | `A_PREDICATE_SPAN` | `shunts` | `Apron shunts` | `span_start_bleed_into_preceding_np` |
| `Blind160_EXPOSED_DIAGNOSTIC` | `en` | `A_PREDICATE_SPAN` | `shunts` | `Basin shunts` | `span_start_bleed_into_preceding_np` |
| `Blind160_EXPOSED_DIAGNOSTIC` | `en` | `C_PREDICATE_SENSE_OR_CONTEXT` | `steers` | `releas` | `context_clause_selection_or_sense` |
| `Blind160_EXPOSED_DIAGNOSTIC` | `en` | `C_PREDICATE_SENSE_OR_CONTEXT` | `steers` | `release 13 torque wrenches` | `context_clause_selection_or_sense` |
| `Blind160_EXPOSED_DIAGNOSTIC` | `en` | `D_PREDICATE_ARGUMENT_STRUCTURE` | `issues` | `issues` | `argument_role_binding(wrong_source_assignment)` |
| `Blind160_EXPOSED_DIAGNOSTIC` | `en` | `D_PREDICATE_ARGUMENT_STRUCTURE` | `carries` | `carries` | `argument_role_binding(wrong_source_assignment)` |
| `Blind160_EXPOSED_DIAGNOSTIC` | `en` | `B_PREDICATE_IDENTITY` | `steers` | `alloy axles` | `biaffine_predicate_query_drift_to_theme` |
| `Blind160_EXPOSED_DIAGNOSTIC` | `en` | `B_PREDICATE_IDENTITY` | `steers` | `destination remains unassigned` | `verb_vs_status_cue_confusion` |
| `Blind160_EXPOSED_DIAGNOSTIC` | `zh` | `E_CROSS_LINGUAL` | `运抵` | `抵` | `zh_tokenizer_split_or_span_start_clip` |
| `Blind160_EXPOSED_DIAGNOSTIC` | `zh` | `E_CROSS_LINGUAL` | `换装` | `换` | `zh_tokenizer_split_or_span_start_clip` |
