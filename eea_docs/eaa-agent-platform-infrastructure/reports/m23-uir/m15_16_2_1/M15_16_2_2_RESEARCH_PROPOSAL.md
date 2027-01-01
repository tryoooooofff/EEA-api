# NLA M15.16.2.2 / M15.17 Next-Stage Research Proposal

## 1. Central Scientific Discovery from M15.16.2.1
Our controlled experiments revealed **two structural bottlenecks** in `S2-12M` that cannot be solved by 120 CPU steps alone:
1. **Pooling Symmetry Collapse**: Mean-pooling (`sum(seq_hidden) / T`) forces sentences with identical token bags (`"A transfers X to B"` vs `"B transfers X to A"`) to have near-unit cosine similarity (`0.9994`), yielding `0.0%` discrimination on `relationship_direction` and `entity_coreference` even when full-backbone contrastive training improves overall pair accuracy (`0.2083 -> 0.4083`) and linear probe accuracy (`op_probe: 0.9667`, `nrole_probe: 1.0000`).
2. **Severe EN–ZH Pretraining Asymmetry**: `val_ppl_zh = 623.62` vs `val_ppl_en = 49.67` (`12.5×` gap) on general UD prose, caused by insufficient Chinese exposure and fine-grained character/subword segmentation limits in the `12,288`-token vocabulary.

## 2. Proposed M15.16.2.2 / M15.17 Architectural & Pretraining Upgrades
1. **Directional Multi-Head Pooling for Foundation Contrastive Pretraining**:
   - Keep `BilingualTransformerEncoder` weights 100% compatible, while training a lightweight **2-query directional pooling head** (`[CLS_attn, order_aware_attn]`) during foundation contrastive pretraining so directional swaps (`A->B` vs `B->A`) and coreference swaps are cleanly separable without distorting token-level MLM states.
2. **Scaled Bilingual General Corpus (`~200M–500M` tokens, 50/50 EN–ZH balanced)**:
   - Scale beyond the `18.6k`-sentence UD seed using open `CC-BY-SA` / `MIT` / `Apache-2.0` EN+ZH encyclopedic, instructional, and parallel corpora (e.g., Wikipedia EN/ZH + OPUS/WMT open parallel sets) in the user's `2× T4` run to drive `val_ppl_zh` from `~620` down toward `< 60`.
3. **Tokenizer Coverage Audit & Optional Vocabulary Extension**:
   - Evaluate whether expanding `12,288 -> 16,384` (adding frequent Chinese bigrams/trigrams while preserving all `S2` special/symbol IDs) reduces ZH byte-fallback and shortens sequence length by `20–30%`.
4. **Two-Stage Downstream Validation (`M15.16.2` Integration)**:
   - Train `ContextualSemanticNetV2` on `2× T4` from BOTH (a) original `S2-12M` and (b) formally pretrained `S2-12M-Foundation` under identical hyperparameters, comparing `M15.16.2 Held-out140` exact match as the decisive end-to-end gate.
