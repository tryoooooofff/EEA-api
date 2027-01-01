# NLA M12 — Agent Teacher Research Journal

Persistent chronological lab notebook for the NLA M12 Agent Teacher mission (autonomous semantic
corpus generation, multi-layer validation, leakage control, Student 300K & Flash data-scaling
experiments, and failure-driven iteration).

## 0. Preflight & Repository Audit (2026-11-28)

- Active working branch: `arena/45f74588-eea`, branched directly from `1cbd7b2` (`Merge pull request #8 from tryoooooofff/arena/8af9364e-eea`).
- PR #9 (`arena/5f40aaac-eea`, Local Teacher Model Deployment) confirmed OPEN and UNMERGED. Untouched per Section 0 rules (never merged, closed, cherry-picked, or modified).
- Hardware verified: 2 vCPU, 3.8 GiB RAM, no GPU (CPU-only, matching Stage 0 hardware audit).
- Local Python `.venv` created under gitignored `eaa-agent-platform-infrastructure/training/.venv` with `torch 2.15.0+cu132` (CPU mode) and `numpy 2.4.6`.
- All baseline regression suites re-verified PASS prior to any M12 changes:
  - `s4_tests.py`: 8/8 PASS
  - `s5_tests.py`: 15/15 PASS
  - `s6_tests.py`: 38/38 PASS
  - `flash_tests.py`: 7/7 PASS
- `.gitignore` updated so new M12 checkpoints (`training/nla/m23-uir/agent_teacher/checkpoints/*.pt`) are never committed.

## 1. Stage 6 Training Corpus Audit (Baseline Semantic Coverage)

Measured on committed `training/nla/m23-uir/data/stage6/`:
- `train.jsonl`: 8,450 rows, 27 families, 7,210 unique surface texts (1,240 exact duplicates!),
  **only 102 unique delexicalized skeletons**, **299 unique tokens**, TTR = `0.0023`, bigram entropy = `8.621 bits`.
- Language skew: EN `7,020` (83.1%), ZH `910` (10.8%), Mixed `520` (6.2%).
- Label skew:
  - `ambiguity_status`: `clear` 8,190 (96.9%) vs `ambiguous` 260 (3.1%).
  - `missing_info`: `complete` 7,670 (90.8%) vs `missing` 780 (9.2%).
  - `num_requested_outputs`: 1 -> 6,110 (72.3%), 2 -> 1,560 (18.5%), 3 -> 260 (3.1%), 4 -> 260 (3.1%), overflow(5) -> 260 (3.1%).
- Tool skew: `add` (4,221) and `lcm` (3,120) dominate; `median` (260), `range` (260), `mean` (399), `divide` (701) are underrepresented.
- Key architectural constraints discovered from inspecting `s5_state.py`, `s6_state.py`, `m23_tokenizer.py`, `s6_trainer.py`, `s6_evaluator.py`, and `flash_model.py`:
  1. `MAX_TOKEN_LEN = 48` (CJK is character-tokenized -> keep Chinese/Mixed texts concisely under ~44 tokens so critical trailing questions/numbers are never truncated!).
  2. `MAX_KNOWN_VALUES = 8`, `MAX_TOOL_RESULTS = 6`, `MAX_REFS = 14`, `MAX_OUTPUTS = 4` (plus `OVERFLOW = 5`), `MAX_STEPS = 26`.
  3. `VARIADIC_TOOLS = {"mean", "median", "range"}` always operate on `ref_table[:known_count]` in Stage 6's `resolve_tool_operands` -> any episode calling variadic tools must have `known_values` equal to the exact variadic operand list.
  4. `m23_tools.py` closed tool set: `add`, `subtract`, `multiply`, `divide`, `mean`, `median`, `range`, `gcd`, `lcm`. Percentages, ratios, comparisons, and unit conversions map cleanly to exact 1-to-1 grounded multi-step or single-step operations over this closed toolset.

## 2. Schema Freeze (`m12-semantic-v1.0`) & Lossless Bidirectional Adapter

- Frozen schema written at `agent_teacher/schemas/semantic_schema.json`.
- Cleanly separates `requested_outputs`, `intermediate_goals`, and `depends_on` (`source -> target`, verified against Stage 6 `EpisodeBuilder` execution order).
- `schemas/schema_adapter.py` implements:
  - `to_stage6_row(m12_row)`: actively compiles `depends_on` into topological `select_goal` ordering + operand ref bindings, compiles `intermediate_goals` into `call_tool` + `observe(chain_continues=True)` chains, propagates failed dependencies as `mark_unresolved`, and handles capacity overflow (`> MAX_OUTPUTS`) via `NUM_REQUESTED_OUTPUTS_OVERFLOW_CLASS`.
  - `from_stage6_row(s6_row)`: lifts any Stage 6 row into valid `m12-semantic-v1.0` format with explicit `intermediate_goals` and `depends_on`.

## 3. Phase A — Pilot Generation, Bugs Caught & Linguistic Polish (2026-11-28)

- Built the full 3-layer validation pipeline (`validate_schema.py`, `verify_math.py`, `validate_semantics.py`, `detect_duplicates.py`, `audit_families.py`), anti-shortcut quality metrics (`corpus_quality.py`), and split-disjoint bilingual compositional generators (`linguistic_bank.py`, `generate_semantic_groups.py`, `generate_contrast_sets.py`, `generate_trajectories.py`, `generate_corpus.py`).
- **Bugs caught and fixed prior to Pilot #2**:
  1. `dual_dependent_rev` loop in `generate_trajectories.py` looped indefinitely when `a == b`; fixed operand sampling guard.
  2. `m23_tokenizer.Tokenizer` exposes `tok.vocab` as `list[str]` (not a dict / `.stoi`), with `PAD=0, UNK=1, NUM=2, BOS=3, EOS=4`; aligned all callers.
  3. `s6_deterministic_baseline.run_oracle(row: dict)` operates on a single row dict, not a list; fixed in `validation/verify_math.py`.
  4. **Pilot #1 (`1,887 / 2,016` accepted, `129` quarantined)**: Root-caused `128` Oracle replay failures (`MODE-SCHEDULE MISMATCH`) on `ambiguity_status="ambiguous"` rows: Stage 6 `EpisodeSimulator` strips `"none"` from `parsed_types` as slot padding. Aligned `schema_adapter.py` with Stage 6's `fam_ambiguous_selection` placeholder (`type="add", status="unresolved", value=None`), preserving explicit `ambiguity_status="ambiguous"` in M12 schema space.
- **Pilot #2 (`datasets/pilot/pilot_audit.json`, 2.28s)**:
  - **`2,014 / 2,016` accepted (99.90%)**, `100%` schema & Math/Oracle replay pass, `151 / 151` contrast groups intact, `1,938` unique skeletons (`skeleton_ratio = 0.9623`, mean `1.04`, max `3`), `vocab_size = 640`, `bigram_entropy = 9.7307 bits`.
  - Quarantined `2` genuine edge cases (`semantic:ambiguous_lacks_independent_ambiguity_cue`: 1, `contrast_group:broken_group`: 1).
  - Applied 3 targeted linguistic polish edits in `linguistic_bank.py` & `generate_contrast_sets.py` before launching Phase B.

## 4. Phase B — Frozen M12 Corpus Lock & Regression Testing (2026-11-28)

- Executed `generate_corpus.py --phase full --train-target 5200 --dev-target 750 --acc-target 750` (`36.36s` CPU).
- **Frozen Phase B Counts** (`datasets/manifests/m12_manifest.json`, `frozen_acceptance_before_student_selection: true`):
  - `m12_train.jsonl`: **5,821** accepted (`3` exact dupes quarantined; `437/437` contrast groups intact)
  - `m12_dev.jsonl`: **826** accepted (`14` polarity/cue failures quarantined; `70/70` contrast groups intact)
  - `m12_acceptance.jsonl`: **835** accepted (`5` quarantined; `70/70` contrast groups intact)
  - `quarantined/m12_quarantined.jsonl`: **22** total quarantined with explicit machine-readable reasons.
- **Diversity vs. Stage 6 Train (`8,450`, `corpus_quality.py` exact audit)**:
  - Unique skeletons: `113 -> 5,349` (**47.3×**); skeleton ratio: `0.0134 -> 0.9189` (**68.6×**); mean rows/skeleton: `74.78 -> 1.09`; exact duplicate rate: `14.67% -> 0.00%`; vocab: `299 -> 644` (**2.15×**); bigram entropy: `8.3939 -> 9.7423 bits`; languages: `42.7% EN / 37.5% ZH / 19.8% Mixed`; max token length `44 <= 48` (0 truncation).
- **Zero-Leakage Audit**: **`0 / 18` violations (`zero_leakage: true`)** across exact text, masked skeletons, template families (`train=299 / dev=133 / acc=135` disjoint), contrast group IDs, Stage 6 train cross-overlap, and `>= 0.88` near-duplicate skeleton checks.
- **Train-Only Shared Tokenizer**: `datasets/m12_shared_tokenizer.json` fit strictly on `data/stage6/train.jsonl + agent_teacher/datasets/m12_train.jsonl` (`V = 796`). Measured OOV rates: `s6_train = 0.00%`, `m12_train = 0.00%`, `m12_dev = 16.04%`, `m12_acceptance = 16.90%`, `s6_acceptance = 9.86%`, `stage5_natural = 13.38%`.
- **Unit & Integrity Tests (`agent_teacher/agent_teacher_tests.py`)**: **5/5 suites PASS** (including 27-family Stage 6 round-trip lift, adversarial validation rejection, leakage injection detection, and SHA-256 manifest verification).

## 5. Controlled Baseline Student Scaling (18 Runs: 300K `Aplusplus` & 1.17M `FlashA`)

- Built `evaluation/student_scaling_runner.py` with dual compute controls (`step_ctrl` matching Condition A gradient steps + `epoch_matched`), shared train-only tokenizer, and multi-benchmark free-running evaluation (`m12_acceptance`, `s6_acceptance`, `stage5_natural` via `s5_evaluator.score_episode` since Stage 5 Natural lacks `"steps"`).
- Note on `flash_model.py`: exports `ARCHITECTURES` (not `FLASH_ARCHITECTURES`) and uses embedding key `language_encoder.embedding.weight`.
- Completed **all 18 baseline runs** (plain Adam `lr=2e-3`, seeds `17, 29, 43`, 2-way `OMP_NUM_THREADS=1` parallelism) and aggregated `reports/scaling_results/scaling_summary.json`:
  - **326K `Aplusplus` (`epochs=12`, `step_ctrl=3,180`)**:
    - Cond A (+0): `M12_ACC EM = 0.1409 ± 0.0045` | `S6_ACC EM = 0.4597` | `NAT strict = 0.5076`
    - Cond B (+1,500): `M12_ACC sc=0.3465 / ep=0.3505` | `S6_ACC = 0.4746` | `NAT = 0.4543`
    - Cond C (+3,000): `M12_ACC sc=0.3266 / ep=0.3537` | `S6_ACC = 0.3620` (ep12 loss spikes) | `NAT = 0.4914`
    - Cond D (+5,821): `M12_ACC sc=0.3661 ± 0.0294 / ep=0.4040 ± 0.0591` (**+26.3 pp, 2.87×**) | `S6_ACC = 0.5459` (**+8.6 pp**) | `NAT = 0.4305` (dipped).
  - **1.17M `FlashA` (`epochs=10`, `step_ctrl=2,650`)**:
    - Cond A (+0): `M12_ACC EM = 0.1541 ± 0.0398` | `S6_ACC = 0.5380` | `NAT = 0.4476`
    - Cond D (+5,821): `M12_ACC sc=0.3717 / ep=0.4188 ± 0.0999` (seed 17 = `0.5341`) | `S6_ACC = 0.5537` | `NAT = 0.5267` (**+7.9 pp**, beating 300K on all 3 frozen benchmarks even before Cycle 1!).

## 6. Failure-Driven Investigation Cycle 1: The Untrained-`<unk>` Discovery & 12-Run Verification

- **Strict Dev-Only Diagnostics (`m12_dev` + training logs + checkpoint weight delta)**:
  1. Execution heads were already solved (`action = 0.996`, `tool = 0.987`, `operand_a/b = 0.988–0.991`, `done = 1.000`) while `parsed_types` stalled at `0.415–0.429`.
  2. Constant-LR Adam (`lr=2e-3`, zero decay) caused violent late-epoch spikes (`FlashA Cond D` seed 17 ep 9 `0.0019 -> 0.1848`; `Aplusplus Cond C` seed 17 ep 12 `0.0025 -> 0.0672`; `Aplusplus Cond D` seed 43 ep 11 `0.0027 -> 0.0918`).
  3. **Smoking-gun weight audit (`m12-FlashA-condD-seed17-epoch10.pt` vs. fresh seed 17 init)**: Because `V = 796 < 2,500`, training had `0.00%` `<unk>`, so `language_encoder.embedding.weight[1]` (`<unk>`) received literally **`max_abs_delta = 0.00000000`** across all `4,460` steps, leaving a frozen random vector of L2 norm `8.4342` injected into `9.9%–16.9%` of tokens on every unseen split and collapsing 3-number `<unk>`-heavy dev episodes onto `(a+b)*c`!
- **Cycle 1 Hypothesis & Zero-Architecture-Change Intervention**:
  - Added `--unk-dropout 0.12` (randomly masking 12% of content tokens `id >= 5` to `<unk>` on the fly during training only, preserving `<pad>=0, <unk>=1, <num>=2, <bos>=3, <eos>=4`), `--cosine-lr` (`2e-3 -> 2e-5`), and `--weight-decay 1e-4` to `student_scaling_runner.py`.
- **Cycle 1 Verification (12 Controlled Runs, `reports/scaling_results_cycle1/scaling_summary.json`)**:
  - Verified `<unk>` embedding trained cleanly: `max_abs_delta = 0.209012`, `l2_delta = 0.6639` (on par with `<num>` `0.206485 / 0.7013`); zero late-epoch loss spikes across all 12 runs.
  - **326K `Aplusplus` Cycle 1 (3-seed mean)**:
    - `Cond A_c1`: `M12_ACC = 0.1721 ± 0.0066` | `S6_ACC = 0.6014` (+14.2 pp!) | `NAT = 0.5143`
    - `Cond D_c1`: `M12_ACC sc=0.4303 / ep=0.4830 ± 0.0547` (+7.9 pp over Base D) | `S6_ACC = 0.5850 ± 0.0049` | `NAT = 0.5676` (**+13.7 pp over Base D!**)
  - **1.17M `FlashA` Cycle 1 (3-seed mean)** — **HISTORIC BREAKTHROUGH**:
    - `Cond A_c1`: `M12_ACC = 0.1808 ± 0.0224` | `S6_ACC = 0.6745` | `NAT = 0.5105`
    - **`Cond D_c1`**: **`M12_ACC sc = 0.5944 ± 0.0389 / ep = 0.6591 ± 0.0285`** (seeds `0.6263, 0.6778, 0.6731`; **+47.83 pp / 3.65× over Cond A_c1**, **+24.03 pp & 3.5× lower variance over Base Flash D**, **+17.61 pp over 300K `Aplusplus D_c1`!**) | **`S6_ACC = 0.7446 ± 0.0344`** (seeds `0.7282, 0.7215, 0.7841`; **+35.4 pp over historical Flash `0.391`**, **+15.96 pp over 300K `Aplusplus D_c1`!**) | **`NAT strict = 0.5781, per_out = 0.5904`** (`paraphrase 0.873`, `colloquial 0.733`, `near_miss 0.687`, `insuff_info 1.000`).
    - Cross-lingual parity on `M12_ACC`: `en = 0.6636`, `mixed = 0.6590`, `zh = 0.6547` (max gap **0.89 pp**!).

## 7. Post-Cycle-1 Root-Cause Discovery: Ambiguity Head vs. Working-Memory Controller Disconnect

- Audited why `NAT ambiguous_requiring_clarification` and `m12_dev m12_ambiguous_request` scored `0.000` EM even while `FlashA D_c1` reached `AMB F1 = 0.677 / PR-AUC = 0.770` on `M12_ACC` and `AMB F1 = 0.777 / P = 1.000` on `S6_ACC`.
- Direct free-running trace on all 50 Stage 5 Natural `ambiguous_requiring_clarification` rows (`FlashA D_c1`, seed 17) proved: **`decoded_ambiguity == 'ambiguous'` on `45 / 50 (90.0%)` of real-world ambiguous prompts** (vs. `15 / 50 = 30.0%` for `FlashA A_c1`), YET `outputs[0]['status'] == 'resolved'` on all 50!
- **Root Cause**: Stage 5/6 working-memory state (`FEATURE_DIM = 119`) encodes `known_values` count (so `missing_info` hits `100%` abstention) but has **NO `ambiguity_detected` feature slot**, and `EpisodeSimulator` never gates `call_tool` on `decoded_ambiguity`. Thus step-2 execution sees `[1 output(type='add'), 3 known_values]`—indistinguishable from an unambiguous `add` problem.
- Documented as **P0 for M13 / Stage 7** alongside indexed `<num_i>` placeholders, subword tokenization, and targeted Agent Teacher V2 coverage of branching DAGs, distractors, and `div_zero_safe_stop`.

