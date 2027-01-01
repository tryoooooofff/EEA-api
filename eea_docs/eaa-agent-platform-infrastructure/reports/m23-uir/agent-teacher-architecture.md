# NLA M12 — Agent Teacher Architecture Design

- **Milestone**: M12 — Agent Teacher (Autonomous Semantic Corpus Generation & Student Intelligence Improvement)
- **Date**: 2026-11-28
- **Status**: Complete (Phase A Pilot, Phase B Frozen Corpus, 18-Run Baseline Scaling, 12-Run Cycle 1 Investigation)
- **Workspace Package**: `eaa-agent-platform-infrastructure/training/nla/m23-uir/agent_teacher/`

---

## 1. Scientific Motivation: Why Stage 6 Hit a Data-Diversity & Representation Ceiling

Before M12, the NLA M23-UIR program proved that a tiny (~300K parameter) unified recurrent agent (`Aplusplus`) could learn exact working-memory orchestration and tool invocation (`action >= 0.99`, `tool >= 0.99`), while failing to generalize linguistically to unseen formulations:

1. **Template-collapse bottleneck in Stage 6**: Auditing `data/stage6/train.jsonl` (8,450 rows across 27 families) reveals only **113 unique template skeletons** (`skeleton_ratio = 0.0134`), an average of **74.78 rows per skeleton** (max **293 rows** for a single skeleton), **14.67% exact text duplicates**, a vocabulary of only **299 tokens**, and heavy English skew (**83.08% EN / 10.77% ZH / 6.15% Mixed**).
2. **Historical Flash null result**: In Stage 6, scaling Student capacity ~3.6× from 326K (`Aplusplus`) to 1.17M (`FlashA`) did *not* improve unseen generalization (`FlashA` `0.391` vs. `Aplusplus` `0.431` on Stage 6 Acceptance), leaving open whether Flash failed due to architecture or data starvation.
3. **Why naive synthetic data fails**: Generating thousands of paraphrases by simple number substitution (`f"What is {a} + {b}?"`) inflates row count without expanding semantic support, leaks surface templates across train/eval splits, risks arithmetic/trajectory errors, or lets Students memorize spurious lexical shortcuts.

M12 introduces an **Autonomous Agent Teacher** whose purpose is to generate **semantically diverse, structurally verified, split-disjoint, contrast-paired bilingual corpora** and test—under strictly controlled multi-seed experiments—whether richer Teacher data lifts Student generalization and unlocks Flash capacity scaling.

---

## 2. System Architecture Overview

The M12 Agent Teacher pipeline is organized as a modular, self-contained, zero-external-API Python package under `training/nla/m23-uir/agent_teacher/`:

```
agent_teacher/
├── schemas/
│   ├── semantic_schema.json       # Frozen m12-semantic-v1.0 JSON Schema
│   └── schema_adapter.py          # Lossless bidirectional M12 <-> Stage 6 bridge
├── generation/
│   ├── linguistic_bank.py         # Split-disjoint EN / ZH / Mixed surface bank
│   ├── generate_semantic_groups.py# Category 1 (Natural NLU) & 6 (Semantic Groups)
│   ├── generate_contrast_sets.py  # Category 6 (Minimal-Pair Contrast Groups)
│   ├── generate_trajectories.py   # Categories 2, 3, 4, 5 (Multi-Intent, Planning, Recovery, Ambiguity/MI)
│   └── generate_corpus.py         # Pilot & Full CLI orchestrator + SHA-256 manifest lock
├── validation/
│   ├── validate_schema.py         # Layer 1: Structural & type/enum/range enforcement
│   ├── verify_math.py             # Layer 2: Independent arithmetic + Stage 6 OracleEpisodeSimulator replay
│   ├── validate_semantics.py      # Layer 3: Non-circular independent lexical/semantic + contrast-group verification
│   ├── detect_duplicates.py       # Intra-split dedup, skeleton cap, 18-check cross-split zero-leakage auditor
│   └── audit_families.py          # Family, tool, language, category & depth balance auditor
├── evaluation/
│   ├── corpus_quality.py          # Anti-shortcut diversity metrics (skeleton ratio, n-gram entropy, TTR, token length)
│   └── student_scaling_runner.py  # Controlled multi-seed 300K & Flash trainer/evaluator + Cycle 1 flags
├── datasets/
│   ├── pilot/                     # Phase A pilot accepted/quarantined/audit artifacts
│   ├── m12_train.jsonl            # Frozen Phase B Train (5,821 episodes)
│   ├── m12_dev.jsonl              # Frozen Phase B Dev (826 episodes; used exclusively for diagnostics)
│   ├── m12_acceptance.jsonl       # Frozen Phase B Acceptance (835 episodes; locked before Student selection)
│   ├── m12_shared_tokenizer.json  # Train-only tokenizer fit strictly on Stage 6 Train + M12 Train (V=796)
│   ├── quarantined/               # Quarantined rejected records with machine-readable rejection reasons
│   └── manifests/                 # SHA-256 checksum manifest + full generation audit JSON
├── reports/
│   ├── generation_report.md       # Auto-auditable summary of Phase A & Phase B corpus generation
│   ├── scaling_results/           # 18 baseline per-seed evaluation JSONs + scaling_summary.json
│   └── scaling_results_cycle1/    # 12 Cycle 1 per-seed evaluation JSONs + scaling_summary.json
├── journal/M12_JOURNAL.md         # Chronological scientific log (hypotheses, dead ends, fixes, verdicts)
└── agent_teacher_tests.py         # 5-suite regression & integrity test suite (5/5 PASS)
```

---

## 3. Core Architectural Principles

### 3.1 Strict Separation of Semantics, Trajectory, and Surface Realization
Every episode is generated in three decoupled layers:
1. **Abstract Semantic Graph**: Defines intent, typed `known_values`, explicit `distractors`, `entities`, `relations`, `requested_outputs` (up to 4 valid + overflow classes 5–6), `intermediate_goals`, dependency edges `depends_on`, `ambiguity_status`, `missing_info`, and `capacity_status`.
2. **Deterministic Tool-Grounded Trajectory**: Constructed from the exact `m23_tools.py` tool inventory (`add`, `subtract`, `multiply`, `divide`, `gcd`, `lcm`, `mean`, `median`, `range`) and verified via `s6_deterministic_baseline.OracleEpisodeSimulator` replay before surface rendering is accepted.
3. **Split-Disjoint Bilingual Surface Realization (`linguistic_bank.py`)**: Realizes the semantic graph into English (`en`), Chinese (`zh`), or realistic code-switched Mixed (`mixed`) text across formal, conversational, concise, narrative, and business/engineering registers, with **physically disjoint template pools and register wrappers per split** (`train`, `dev`, `m12_acceptance`).

### 3.2 Six Capability Categories
The Agent Teacher allocates balanced corpus volume across six semantic capability pillars:
- **Category 1 — Natural Language Understanding (`natural_nlu`, ~25%)**: All 9 tools across narrative, colloquial, distractor-bearing, and multi-entity phrasing.
- **Category 2 — Multi-Intent & Multi-Output (`multi_intent_output`, ~15%)**: Dual independent/dependent outputs, triple/quadruple requests, and explicit 5–6 output capacity-overflow episodes.
- **Category 3 — Multi-Step Planning & Dependency (`multi_step_planning`, ~15%)**: 2-step chains (`(a+b)*c`, `(a*b)-c`), 3-step branching DAGs, and 4-step linear chains with explicit `intermediate_goals` and `depends_on` edges.
- **Category 4 — Tool Execution & Recovery (`tool_execution_recovery`, ~15%)**: Division-by-zero safe stops (`failed_safely`), `gcd`/`lcm` zero-first retry recovery, decoy-operand retry, and partial-success multi-output episodes where one sub-goal fails while another succeeds.
- **Category 5 — Ambiguity & Missing-Info Abstention (`ambiguity_missing_info`, ~10%)**: Under-specified operation selection (`needs_clarification`) and missing-operand requests (`missing_info`) requiring safe non-execution.
- **Category 6 — Semantic Generalization & Contrast Sets (`semantic_generalization_contrast`, ~20%)**: Paraphrase semantic groups plus tight minimal-pair **contrast groups** (e.g., `add` vs. `subtract`, `clear` vs. `ambiguous`, `complete` vs. `missing_info`, `single` vs. `multi_output`, `independent` vs. `dependent`) that share surface context and numbers while flipping exactly one semantic target.

### 3.3 Lossless Bidirectional Compatibility with NLA M23-UIR
`schemas/schema_adapter.py` bridges `m12-semantic-v1.0` records to the exact `s6_dataset.py` row structure consumed by `s6_trainer.py`, `s6_evaluator.py`, and `flash_model.py` without altering a single Student architectural parameter or runtime contract:
- **Backward compatibility**: All 27 historical Stage 6 families lift cleanly to `m12-semantic-v1.0` and round-trip back to Stage 6 with 100% Oracle fidelity (verified in `agent_teacher_tests.py` Suite 1).
- **Ambiguity placeholder fidelity**: Stage 6 `EpisodeSimulator` strips `"none"` entries from `parsed_types` as padding; `schema_adapter.py` preserves Stage 6's exact `type="add", status="unresolved", value=None` contract for `ambiguity_status="ambiguous"` rows while maintaining clean `ambiguity_status` metadata in M12 schema space.
- **Zero-truncation guarantee**: Every generated episode fits strictly inside `MAX_TOKEN_LEN = 48` (observed max: `44` train, `42` dev, `40` acceptance).

### 3.4 Fail-Closed Quarantine & Pre-Selection Freezing
No generated candidate ever enters a dataset split directly. Every record must pass:
1. Schema validation (`validate_schema.py`)
2. Independent math + Stage 6 Oracle trajectory replay (`verify_math.py`)
3. Independent non-circular semantic & polarity verification (`validate_semantics.py`)
4. Intra-split deduplication, skeleton frequency cap, and contrast-group completeness checks (`detect_duplicates.py`)

Any failing record (along with broken contrast-group siblings) is routed to `datasets/quarantined/m12_quarantined.jsonl` with explicit rejection reasons. After Phase B generation, `m12_acceptance.jsonl` is locked by SHA-256 in `datasets/manifests/m12_manifest.json` with `frozen_acceptance_before_student_selection: true` and verified by an 18-check zero-leakage audit before a single Student training run begins.

---

## 4. Controlled Student Evaluation Harness

`evaluation/student_scaling_runner.py` implements an apples-to-apples multi-seed evaluation harness:
- **Shared Train-Only Tokenizer**: Fit strictly on `data/stage6/train.jsonl` + `agent_teacher/datasets/m12_train.jsonl` (`V = 796`), guaranteeing zero eval leakage while holding vocabulary constant across Conditions A, B, C, and D.
- **Dual Compute Controls**: Evaluates every augmented run at **both** an exact **step-controlled budget** (matching Condition A's gradient steps: `3,180` for 300K `Aplusplus` at 12 epochs; `2,650` for 1.17M `FlashA` at 10 epochs) **and** an **epoch-matched budget** (`12` / `10` epochs over the combined dataset).
- **Multi-Benchmark Evaluation**: Evaluates every checkpoint on three frozen external/held-out benchmarks simultaneously:
  1. Frozen M12 Acceptance (`m12_acceptance.jsonl`, 835 episodes, unseen template families)
  2. Historical Stage 6 Frozen Acceptance (`s6_acceptance.jsonl`, 894 episodes)
  3. Historical Stage 5 Real-World Natural Expression Benchmark (`natural_expression_benchmark.jsonl`, 350 episodes across 7 real-world categories)
  Plus `m12_dev.jsonl` (826 episodes) reserved exclusively for failure-driven diagnostics.
- **Cycle 1 Diagnostic Extensions**: Supports `--unk-dropout`, `--cosine-lr`, `--weight-decay`, `--results-subdir`, and `--tag` to run controlled ablation/remediation cycles without touching Student model architectures or dataset splits.
