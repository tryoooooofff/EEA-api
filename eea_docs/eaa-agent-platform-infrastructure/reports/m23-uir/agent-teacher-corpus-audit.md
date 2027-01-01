# NLA M12 — Agent Teacher Corpus Audit Report

- **Milestone**: M12 — Agent Teacher
- **Corpus Version**: `m12-agent-teacher-v1.0` (`m12-semantic-v1.0`)
- **Locked Timestamp (UTC)**: `2026-11-28T17:08:58.176744+00:00`
- **Source of Truth**: `agent_teacher/datasets/manifests/m12_manifest.json`, `agent_teacher/datasets/manifests/m12_generation_audit.json`, `agent_teacher/datasets/pilot/pilot_audit.json`

---

## 1. Executive Summary

The M12 Agent Teacher generated and verified **7,482 accepted bilingual semantic episodes** across three strictly isolated splits (**5,821 Train / 826 Dev / 835 Frozen M12 Acceptance**; 22 quarantined; 99.71% acceptance rate) in 36.36 seconds on CPU.

Compared against the historical Stage 6 training corpus (`8,450` rows), **M12 Train (`5,821` rows) achieves**:
- **47.3× more unique surface skeletons** (`5,349` vs. `113`)
- **68.6× higher skeleton diversity ratio** (`0.9189` vs. `0.0134`)
- **68.6× lower skeleton repetition** (`1.09` mean rows/skeleton vs. `74.78`; max `6` vs. `293`)
- **0.00% exact duplicates** (vs. `14.67%` in Stage 6 Train)
- **2.15× larger vocabulary** (`644` vs. `299` tokens) and **+1.35 bits higher bigram entropy** (`9.7423` vs. `8.3939` bits)
- **True trilingual balance**: `42.71% EN / 37.50% ZH / 19.79% Mixed` (vs. Stage 6's `83.08% EN / 10.77% ZH / 6.15% Mixed`)
- **0 / 18 leakage violations** (`zero_leakage: true`) with completely disjoint template families across Train (`299`), Dev (`133`), and Frozen M12 Acceptance (`135`).

---

## 2. Quantitative Diversity Comparison: Stage 6 Train vs. M12 Splits

| Metric | Stage 6 Train (Baseline) | M12 Train | M12 Dev | M12 Acceptance (Frozen) | M12 Train vs. S6 Ratio |
|---|---:|---:|---:|---:|---:|
| Accepted Episodes | 8,450 | **5,821** | **826** | **835** | 0.69× |
| Unique Exact Texts | 7,210 | **5,821** | **826** | **835** | — |
| Exact Duplicate Rate | 14.67% | **0.00%** | **0.00%** | **0.00%** | Eliminated |
| Unique Skeletons | 113 | **5,349** | **765** | **777** | **47.34×** |
| Skeleton Ratio (`unique / n`) | 0.0134 | **0.9189** | **0.9262** | **0.9305** | **68.57×** |
| Mean Rows per Skeleton | 74.78 | **1.09** | **1.08** | **1.07** | **68.6× lower** |
| Max Rows per Skeleton | 293 | **6** | **3** | **3** | **48.8× lower** |
| Vocabulary Size | 299 | **644** | 403 | 369 | **2.15×** |
| Type-Token Ratio (TTR) | 0.00232 | **0.00463** | 0.02191 | 0.01931 | **2.00×** |
| Unigram Entropy (bits) | 6.2204 | **7.3138** | 7.0869 | 7.0124 | **+1.09 bits** |
| Bigram Entropy (bits) | 8.3939 | **9.7423** | 9.1399 | 9.0492 | **+1.35 bits** |
| Trigram Entropy (bits) | 9.1084 | **10.8908** | 9.9835 | 9.8690 | **+1.78 bits** |
| Token Length (`min / p50 / p95 / max`) | `7 / 17 / 31 / 34` | `11 / 25 / 36 / 44` | `11 / 24 / 34 / 42` | `11 / 24 / 34 / 40` | 0 truncated (`<=48`) |
| Unique Semantic Families | 27 | **53** | 38 | 40 | **1.96×** |
| Unique Template Families | 27 | **299** | **133** | **135** | **11.07×** (split-disjoint) |
| Valid Contrast Groups | N/A | **437 / 437** | **70 / 70** | **70 / 70** | 100% intact |

---

## 3. Language, Category, Tool, and Structural Coverage

### 3.1 Language Distribution
| Split | English (`en`) | Chinese (`zh`) | Code-Switched (`mixed`) |
|---|---:|---:|---:|
| Stage 6 Train | 7,020 (83.08%) | 910 (10.77%) | 520 (6.15%) |
| **M12 Train** | **2,486 (42.71%)** | **2,183 (37.50%)** | **1,152 (19.79%)** |
| **M12 Dev** | **358 (43.34%)** | **305 (36.92%)** | **163 (19.73%)** |
| **M12 Acceptance** | **327 (39.16%)** | **334 (40.00%)** | **174 (20.84%)** |

### 3.2 Capability Category Distribution
| Category | M12 Train | M12 Dev | M12 Acceptance |
|---|---:|---:|---:|
| `natural_nlu` | 1,456 (25.01%) | 197 (23.85%) | 206 (24.67%) |
| `semantic_generalization_contrast` | 1,164 (20.00%) | 168 (20.34%) | 168 (20.12%) |
| `multi_intent_output` | 874 (15.01%) | 126 (15.25%) | 126 (15.09%) |
| `multi_step_planning` | 874 (15.01%) | 126 (15.25%) | 126 (15.09%) |
| `tool_execution_recovery` | 874 (15.01%) | 126 (15.25%) | 126 (15.09%) |
| `ambiguity_missing_info` | 579 (9.95%) | 83 (10.05%) | 83 (9.94%) |

### 3.3 Tool Usage Balance Across All 9 Deterministic Tools
| Tool | Stage 6 Train | M12 Train | M12 Dev | M12 Acceptance |
|---|---:|---:|---:|---:|
| `add` | 4,221 | 1,828 | 267 | 257 |
| `subtract` | 2,531 | 1,263 | 180 | 175 |
| `multiply` | 1,248 | 1,829 | 263 | 273 |
| `divide` | 701 | 970 | 144 | 139 |
| `gcd` | 1,040 | 583 | 91 | 99 |
| `lcm` | 3,120 | 1,241 | 93 | 133 |
| `mean` | 399 | 474 | 63 | 42 |
| `median` | 260 | 432 | 50 | 41 |
| `range` | 260 | 251 | 41 | 71 |

Notably, Stage 6 heavily over-represented `add` (`4,221`) and `lcm` (`3,120`) while under-representing `divide`, `mean`, `median`, and `range`. M12 substantially broadens `multiply`, `divide`, `mean`, `median`, and `range` while preserving coverage of all 9 tools in every split.

### 3.4 Multi-Step Planning Depth, Output Cardinality, and Terminal Outcomes (M12 Train / Dev / Acceptance)
- **Intermediate goal depth (`0 / 1 / 2 / 3`)**: Train `4,906 / 416 / 250 / 249` | Dev `692 / 72 / 31 / 31` | Acceptance `701 / 72 / 31 / 31`
- **Requested output counts (`1 / 2 / 3 / 4 / 5 / 6`)**: Train `4,428 / 957 / 218 / 109 / 56 / 53` | Dev `634 / 129 / 21 / 21 / 21 / 0` | Acceptance `630 / 142 / 21 / 21 / 21 / 0`
- **Ambiguity positive rate**: Train `333 / 5,821` (5.72%) | Dev `50 / 826` (6.05%) | Acceptance `51 / 835` (6.11%)
- **Missing-info positive rate**: Train `329 / 5,821` (5.65%) | Dev `50 / 826` (6.05%) | Acceptance `49 / 835` (5.87%)
- **Terminal statuses (M12 Train)**: `ready` (`4,723`), `needs_clarification` (`333`), `missing_info` (`329`), `failed_safely` (`218`), `overflow` (`109`), `partial_success` (`109`).

---

## 4. Shared Train-Only Tokenizer & OOV Profile

`agent_teacher/datasets/m12_shared_tokenizer.json` was fit **strictly on training splits** (`data/stage6/train.jsonl` + `agent_teacher/datasets/m12_train.jsonl`), yielding `vocab_size = 796` (including `<pad>=0`, `<unk>=1`, `<num>=2`, `<bos>=3`, `<eos>=4`).

| Dataset Split | Token OOV (`<unk>`) Rate | Note |
|---|---:|---|
| Stage 6 Train | **0.00%** | In-fit source |
| M12 Train | **0.00%** | In-fit source |
| M12 Dev (unseen template families) | **16.04%** | True OOV linguistic stress test |
| M12 Acceptance (unseen template families) | **16.90%** | True OOV linguistic stress test |
| Historical Stage 6 Acceptance | **9.86%** | Unseen Stage 6 formulations |
| Historical Stage 5 Natural Benchmark | **13.38%** | Real-world natural expressions |

**Scientific discovery from OOV audit**: Because `V = 796 < 2,500`, the train-only tokenizer produces `0.00%` `<unk>` tokens during training while held-out evaluation splits contain `9.86%–16.90%` `<unk>` tokens. As proved in our Failure-Driven Investigation Cycle 1 (`agent-teacher-failure-analysis-and-next-stage.md`), this caused `embedding.weight[1]` (`<unk>`) to receive literally **0.00000000 gradient updates** in baseline training—an unintended pathology discovered and solved in Cycle 1.

---

## 5. 18-Check Zero-Leakage Audit & SHA-256 Frozen Manifest

All 18 cross-split checks in `m12_manifest.json` passed with **zero leakage**:

| Check Category | Measured Violations | Status |
|---|---:|---|
| Exact text overlap (`train↔dev`, `train↔acc`, `dev↔acc`, `s6_train↔dev`, `s6_train↔acc`) | `0, 0, 0, 0, 0` | PASS |
| Normalized skeleton overlap (`train↔dev`, `train↔acc`, `dev↔acc`, `s6_train↔dev`, `s6_train↔acc`) | `0, 0, 0, 0, 0` | PASS |
| Template family overlap (`train↔dev`, `train↔acc`, `dev↔acc`) | `[], [], []` | PASS |
| Contrast group ID overlap (`train↔dev`, `train↔acc`, `dev↔acc`) | `[], [], []` | PASS |
| Near-duplicate skeleton similarity `>= 0.88` (`train↔acc`, `train↔dev`) | `0, 0` | PASS |

### Frozen Artifact Checksums (`m12_manifest.json`)
| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `m12_train.jsonl` | 13,255,276 | `9c69b7a31d8abdec253a7b691eec79b708b83b2628b4d0729d6bab97b06c9552` |
| `m12_dev.jsonl` | 1,847,118 | `f8f7b1a2b0b2fa7d7d21869fa9d34df27e211e1d11275a536844f9b952886cce` |
| `m12_acceptance.jsonl` | 1,895,461 | `8586b050d3aaa128c26c60f99c878fa5cd83a7f0f3ef1d01bfc8c8ca680862ac` |
| `m12_shared_tokenizer.json` | 8,179 | `d09c6f9dabfc8f46fa56170f3bc070e9d0e23adaf5e2a10f011fbcc7de106310` |
| `quarantined/m12_quarantined.jsonl` | 40,569 | `a8fb1037371f974120a8cc501897034dabf97a9de69b2d8fc5fd8105698bb144` |
