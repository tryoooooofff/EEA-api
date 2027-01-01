# NLA M15.16.2.11 — MathGen620 Independent Benchmark Card

- **Total Items:** `620` (`Train +200` max depth 3, `Dev +100` depth 1–6, `Sealed 160` depth 1–6, `Blind OOD 160` depth 2–6)
- **SymPy Validation:** `620/620` exact rational pass (`strict_role_check=True`)
- **Leakage Audit:** `exact_text_overlap=0`, `blind_ood_sig_overlap=0`, `blind_ood_template_overlap=0`, disjoint entities & items per split.
- **Depth Distribution:** `{'train': {1: 110, 2: 60, 3: 30}, 'dev': {1: 46, 2: 24, 3: 12, 4: 6, 5: 6, 6: 6}, 'sealed': {1: 70, 2: 40, 3: 20, 4: 10, 5: 10, 6: 10}, 'blind_ood': {2: 54, 3: 18, 4: 36, 5: 35, 6: 17}}`
- **Language Distribution:** `{'train': {'en': 67, 'mixed': 66, 'zh': 67}, 'dev': {'en': 34, 'mixed': 33, 'zh': 33}, 'sealed': {'en': 54, 'mixed': 53, 'zh': 53}, 'blind_ood': {'en': 53, 'mixed': 54, 'zh': 53}}`
- **Numeric Types Covered (`12`):** `['DATE', 'FRACTION', 'IDENTIFIER', 'IRRELEVANT_NUMBER', 'ORDER_INDEX', 'PERCENTAGE', 'QUANTITY', 'RATE', 'RATIO', 'TIME', 'UNIT_VALUE', 'UNKNOWN_NUMERIC_TYPE']`
- **Sealed & Blind Protection:** Private labels isolated under `.private_labels/` (gitignored) until Phase 7 one-shot frozen eval.
