# NLA M12 — Agent Teacher Corpus Generation Report

- **Generation Version**: `m12-agent-teacher-v1.0`
- **Schema Version**: `m12-semantic-v1.0`
- **Generated (UTC)**: `2026-11-28T17:08:58.176744+00:00`
- **Pipeline CLI**: `training/nla/m23-uir/agent_teacher/generation/generate_corpus.py`
- **Audit JSON**: `training/nla/m23-uir/agent_teacher/datasets/manifests/m12_generation_audit.json`
- **SHA-256 Manifest**: `training/nla/m23-uir/agent_teacher/datasets/manifests/m12_manifest.json`

---

## 1. Phase A — Pilot Generation & Iteration

- **Pilot #1 (initial run)**: Generated `2,016` candidates (`1,887` accepted, `129` quarantined). Root-caused `128` Oracle replay mismatches on `ambiguity_status="ambiguous"` rows to Stage 6 `EpisodeSimulator` stripping `"none"` entries from `parsed_types`. Fixed in `schemas/schema_adapter.py` to match Stage 6's `fam_ambiguous_selection` contract (`type="add", status="unresolved", value=None`).
- **Pilot #2 (`datasets/pilot/pilot_audit.json`, wall time `2.28s`)**:
  - Generated `2,016` -> Schema valid `2,016` -> Math/Oracle valid `2,016` -> Semantic valid `2,015` -> **Accepted `2,014` (99.90%)**, quarantined `2` (`semantic:ambiguous_lacks_independent_ambiguity_cue`: 1, `contrast_group:broken_group`: 1).
  - Contrast groups: `151 / 151` valid (`100%`).
  - Unique skeletons: `1,938` (`skeleton_ratio = 0.9623`, mean `1.04` rows/skeleton, max `3`), vocab `640`, bigram entropy `9.7307` bits.
  - Followed by 3 linguistic polish refinements in `linguistic_bank.py` & `generate_contrast_sets.py` prior to Phase B lock.

---

## 2. Phase B — Full Frozen Corpus Generation (`36.36s` CPU)

Command:
```bash
eaa-agent-platform-infrastructure/training/.venv/bin/python \
  eaa-agent-platform-infrastructure/training/nla/m23-uir/agent_teacher/generation/generate_corpus.py \
  --phase full --train-target 5200 --dev-target 750 --acc-target 750
```

### Split Summary & Validation Funnel
| Split | Generated | Schema Valid | Math/Oracle Valid | Semantic Valid | Accepted | Quarantined | Acceptance Rate | Valid Contrast Groups |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `m12_train.jsonl` | 5,824 | 5,824 | 5,824 | 5,824 | **5,821** | 3 | 99.95% | 437 / 437 |
| `m12_dev.jsonl` | 840 | 840 | 840 | 826 | **826** | 14 | 98.33% | 70 / 70 |
| `m12_acceptance.jsonl` | 840 | 840 | 840 | 836 | **835** | 5 | 99.40% | 70 / 70 |
| **Total** | **7,504** | **7,504** | **7,504** | **7,486** | **7,482** | **22** | **99.71%** | **577 / 577** |

### Anti-Shortcut & Diversity Summary vs. Stage 6 Train
| Metric | Stage 6 Train (`8,450`) | M12 Train (`5,821`) | M12 Dev (`826`) | M12 Acceptance (`835`) |
|---|---:|---:|---:|---:|
| Exact Duplicate Rate | 14.67% | **0.00%** | **0.00%** | **0.00%** |
| Unique Skeletons | 113 | **5,349** (47.3×) | 765 | 777 |
| Skeleton Ratio | 0.0134 | **0.9189** (68.6×) | 0.9262 | 0.9305 |
| Mean / Max Rows per Skeleton | `74.78 / 293` | **`1.09 / 6`** | `1.08 / 3` | `1.07 / 3` |
| Vocabulary Size | 299 | **644** | 403 | 369 |
| Bigram Entropy (bits) | 8.3939 | **9.7423** | 9.1399 | 9.0492 |
| Token Length (`p50 / p95 / max`) | `17 / 31 / 34` | `25 / 36 / 44` | `24 / 34 / 42` | `24 / 34 / 40` |
| Languages (`EN / ZH / Mixed %`) | `83.1 / 10.8 / 6.2` | **`42.7 / 37.5 / 19.8`** | `43.3 / 36.9 / 19.7` | `39.2 / 40.0 / 20.8` |
| Unique Template Families | 27 | **299** | **133** | **135** |

### Zero-Leakage & Integrity Lock
- **Zero Leakage**: `true` (`0 / 18` cross-split violations across exact text, masked skeletons, template families, contrast group IDs, Stage 6 train overlap, and `>= 0.88` near-duplicate skeleton similarity).
- **Train-Only Tokenizer**: `datasets/m12_shared_tokenizer.json` (`V = 796`), fit exclusively on `data/stage6/train.jsonl` + `agent_teacher/datasets/m12_train.jsonl`.
- **Pre-Selection Freeze**: `frozen_acceptance_before_student_selection: true`, verified by SHA-256 checksums in `datasets/manifests/m12_manifest.json` and `agent_teacher_tests.py` (5/5 PASS).
