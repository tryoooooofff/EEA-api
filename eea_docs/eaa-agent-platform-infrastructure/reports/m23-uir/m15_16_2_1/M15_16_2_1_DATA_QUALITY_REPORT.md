# NLA M15.16.2.1 Foundation Corpus & Provenance Report

## 1. Corpus Sources & Licenses
| Source | License | Language | Role | Count |
|---|---|---|---|---:|
| `ud_en_ewt` | `CC-BY-SA-4.0` | `en` | Natural prose / parallel | `12,921` |
| `ud_zh_gsdsimp` | `CC-BY-SA-4.0` | `zh` | Natural prose / parallel | `4,323` |
| `ud_en_pud` | `CC-BY-SA-3.0` | `en` | Natural prose / parallel | `998` |
| `ud_zh_pud` | `CC-BY-SA-3.0` | `zh` | Natural prose / parallel | `933` |
| `ud_zh_cfl` | `CC-BY-SA-4.0` | `zh` | Natural prose / parallel | `285` |
| `authored_semantic_v1` | `MIT` | `en/zh/mixed` | Natural prose / parallel | `1,240` |

## 2. Final Training & Validation Splits (Zero Held-Out Contamination)
- **`foundation_train_prose.jsonl`**: **`18,618`** natural sentences (`{'en': 13277, 'zh': 5341}`)
- **`foundation_prose_val.jsonl`**: **`400`** held-out natural sentences (`{'zh': 200, 'en': 200}`) for EN/ZH perplexity retention checks
- **`foundation_train_pairs.jsonl`**: **`2,132`** semantic & contrastive triplets (`{'cross_lingual_en_zh': 1071, 'relationship_direction': 165, 'entity_coreference': 200, 'minimal_contrast': 419, 'operator_semantics': 139, 'paraphrase_similarity': 138}` — including **`933`** human-translated EN-ZH `UD_PUD` parallel pairs!)
- **Leakage Guard**: Verified zero intersection against `foundation_dev_pairs.jsonl`, sealed `foundation_heldout_pairs.jsonl`, sealed `M15.16.2` `Held-out140`, and `M15.14` `Held-out80`.
