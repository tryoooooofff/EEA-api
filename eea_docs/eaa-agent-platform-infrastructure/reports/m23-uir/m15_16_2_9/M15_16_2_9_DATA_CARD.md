# M15.16.2.9 Data Card — `MathGround680` & Cross-Domain Diagnostic (`48`)

- **Benchmark Name:** `MathGround680` (`680` examples across `4` strictly isolated splits)
- **Splits:** `Train = 240`, `Dev = 120`, `Sealed = 160`, `Blind OOD = 160`
- **Symbolic Validation:** `680 / 680` (`100%`) verified against independent `PredMathIR` v2 + SymPy rational execution (`phase2_benchmark_inspection_140.json` also inspects `140 / 680 = 20.59%` item-by-item with zero annotation discrepancies).
- **Leakage & Template Overlap Audit:**
  - `exact_text_overlap_across_splits_and_protected = 0` (against all splits + `m15_16_2_heldout_140q.jsonl`, `m15_16_2_dev_60q.jsonl`, `m15_13_dev_22.jsonl`, `m15_8_*`)
  - `blind_ood_normalized_template_overlap_with_train = 0`
  - `blind_ood_normalized_template_overlap_with_dev = 0`
- **Secrecy Guarantee:** `Sealed160` and `Blind OOD160` ground-truth labels & `gold_ir` live exclusively in `.private_labels/` (gitignored, excluded from git and public GitHub releases). Public `data/` ships only `math_sealed_160_inputs.jsonl` and `math_blind_160_inputs.jsonl` (IDs, split/family/language metadata, and question text).

## 1. Language Distribution (Balanced Across All 9 Families)

| Split | Total | `en` | `zh` | `mixed` |
| --- | ---: | ---: | ---: | ---: |
| `train` | 240 | 81 | 81 | 78 |
| `dev` | 120 | 45 | 39 | 36 |
| `sealed` | 160 | 54 | 53 | 53 |
| `blind_ood` | 160 | 54 | 54 | 52 |

## 2. Reasoning Families (`9` Balanced Families)

1. `numeric_role_filtering` (`27 / 14 / 18 / 18`)
2. `entity_transfer_conservation` (`27 / 14 / 18 / 18`)
3. `predicate_polarity_direction` (`27 / 14 / 18 / 18`)
4. `rate_time_accumulation` (`27 / 13 / 18 / 18`)
5. `percentage_and_reverse` (`27 / 13 / 17 / 18`)
6. `ratio_and_partition` (`27 / 13 / 17 / 18`)
7. `sequential_multi_step_dag` (`26 / 13 / 18 / 18`)
8. `conditional_branch` (`26 / 13 / 18 / 17`)
9. `clarification_contradiction` (`26 / 13 / 17 / 17`)

## 3. Separate Non-Math Cross-Domain Diagnostic (`48` items)

- Kept **strictly separate** from `MathGround680` math accuracy (`phase8_cross_domain_transfer.json`).
- Covers `3` structural reasoning domains (`16` items each, balanced `en/zh/mixed`): `resource_capacity`, `state_conservation`, and `causal_threshold`.
