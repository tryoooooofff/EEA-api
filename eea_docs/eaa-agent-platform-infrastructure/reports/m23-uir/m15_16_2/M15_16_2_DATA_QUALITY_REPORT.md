# NLA M15.16.2 Data Quality & Leakage Audit Report

## 1. Corpus Summary (100% IR & SymPy Verified)
| Split | Count | Unique Domains | IR Verified | SymPy Verified | SHA-256 | Visibility |
|---|---:|---:|---:|---:|---|---|
| `m15_16_2_train.jsonl` | `3497` | `45` | `3497` | `3497` | `bb2299e838c1afdc868f9d3013b4c9dd4ff77476136ce08a7f8147ed7dda2291` | Private Repo + Release |
| `m15_16_2_dev_60q.jsonl` | `60` | `15` | `60` | `60` | `b10ca980dbed1e9f339de6176b545bdaea73ea2fcbc293b88916635735bce257` | Private Repo + Release |
| `m15_16_2_heldout_140q.jsonl` | `140` | `25` | `140` | `140` | `0ed79e6eb304c87639fd27da1ebb199c190b9d1c463591eb9439aeb7101752b7` | **SEALED (Private Restricted)** |

## 2. Leakage Audit (`all_zero_leakage: True`)
- Exact question overlap (`train vs dev`, `train vs heldout`, `dev vs heldout`, `vs m15_14_heldout_80q`): **`0 / 0 / 0 / 0`**
- Normalized text overlap: **`0 / 0 / 0`**
- Delexicalized `<NUM>` template skeleton overlap: **`0 / 0 / 0`**
- Domain overlap across splits (`45` train / `15` dev / `25` held-out): **`0 / 0 / 0`**
- Sealed `heldout_140q` SHA-256 distinct from lost M15.16 (`917fe9bc...`): **`True`** (`0ed79e6eb304c87639fd27da1ebb199c190b9d1c463591eb9439aeb7101752b7`)

## 3. Distribution (Train `N=3497`)
- **Languages**: `{'en': 1224, 'zh': 1138, 'mixed': 1135}`
- **Categories**: `{'numeric_roles_distractors': 600, 'entity_identity_coref': 450, 'operator_argument_semantics': 700, 'conditions_branches': 350, 'multi_step_dag_multi_output': 800, 'clarification_contradictions': 247, 'paraphrases_minimal_contrasts': 350}`
- **Intents**: `{'single_goal': 1988, 'multi_entity_chain': 112, 'conditional_branch': 350, 'multi_output_parallel': 160, 'sequential_chain': 160, 'combined_dag': 480, 'partial_clarify': 122, 'contradiction_clarify': 42, 'ambiguous_clarify': 42, 'overflow_clarify': 41}`
- **Unique Ops Covered**: `17`
