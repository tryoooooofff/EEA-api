# M14 Stage 1 — E5 Capability Regression & Forgetting Forensics Report

- **Date**: 2026-11-28 (UTC)
- **Immutable Baseline**: `E5_CorefCombined-seed43.pt` (SHA-256 `19d13508af8f250a40519402f7f656e06f51753c9e04bc6286165d5324f729f7`)
- **Evaluator**: `training/nla/m23-uir/m14/m14_regression_eval.py` (uses unmodified `rel_runtime.run_m13_rel_turn` and unmodified frozen historical test suites)

---

## 1. Full E5 Historical Regression Table (All 8 Frozen Suites + Separate Practical Diagnostic)

> Historical benchmarks below are strictly **regression-only** checks verifying whether M14 Stage 1 language pretraining damages E5's mathematical-symbol, relational-graph, or entity-coreference intelligence. The 8 recovered user practical queries are reported in the rightmost column strictly as a **separate historical diagnostic** (never blended with regression or acceptance).

| Model (Seeds) | Phase 5 60Q E2E | P5 Sym / Mean / Rel / Bind / Op (%) | Studio 4Q | Phase 2 38Q | Phase 6 18Q | CorefSwap 10Q | Bench B 30Q | Bench C 30Q | Frozen 15Q | *Practical Diag 8Q (sep)* |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`E0` / `E0_FrozenProbe`** (s43) | **53/60 (88.3%)** | 88.3 / 91.7 / 93.3 / 98.3 / 95.0 | **4/4** | 36/38 | **18/18** | **10/10** | **29/30** | **28/30** | **13/15** | *5/8* |
| `E1_PureMLM` (s17) | 39/60 (65.0%) | 88.3 / 90.0 / 91.7 / 90.0 / 76.7 | 3/4 | 33/38 | 14/18 | 9/10 | 22/30 | 21/30 | 6/15 | *4/8* |
| `E1_PureMLM` (s29) | 37/60 (61.7%) | 88.3 / 88.3 / 90.0 / 88.3 / 75.0 | 4/4 | 33/38 | 15/18 | 8/10 | 24/30 | 22/30 | 8/15 | *5/8* |
| `E1_PureMLM` (s43) | 37/60 (61.7%) | 88.3 / 86.7 / 90.0 / 86.7 / 73.3 | 3/4 | 33/38 | 12/18 | 9/10 | 21/30 | 21/30 | 7/15 | *5/8* |
| **`E1_PureMLM` (3-seed mean ± std)** | **37.7 ± 1.2 (62.8%)** | **Catastrophic `-25.6 pp` drop** | 3.3/4 | 33.0/38 | 13.7/18 | 8.7/10 | 22.3/30 | 21.3/30 | **7.0 ± 1.0** | *4.7/8* |
| `E2_MLM_RelReplay` (s43) | 49/60 (81.7%) | 88.3 / 91.7 / 91.7 / 95.0 / 90.0 | **4/4** | 36/38 | **18/18** | **10/10** | 28/30 | 26/30 | 8/15 | *5/8* |
| `E3_ControlledJoint` (s43) | 48/60 (80.0%) | 88.3 / 91.7 / 91.7 / 96.7 / 86.7 | **4/4** | **37/38** | 17/18 | 8/10 | **29/30** | **28/30** | 12/15 | *5/8* |
| `E4_PartialFreeze` (s17) | **52/60 (86.7%)** | 88.3 / 91.7 / 93.3 / 98.3 / 95.0 | **4/4** | 36/38 | **18/18** | **10/10** | **29/30** | **28/30** | **13/15** | *5/8* |
| `E4_PartialFreeze` (s29) | **52/60 (86.7%)** | 88.3 / 91.7 / 93.3 / 98.3 / 95.0 | **4/4** | 36/38 | **18/18** | **10/10** | **29/30** | **28/30** | **13/15** | *5/8* |
| `E4_PartialFreeze` (s43) | **52/60 (86.7%)** | 88.3 / 91.7 / 93.3 / 98.3 / 95.0 | **4/4** | 36/38 | **18/18** | **10/10** | **29/30** | **28/30** | **13/15** | *5/8* |
| **`E4_PartialFreeze` (3-seed mean ± std)** | **52.0 ± 0.0 (86.7%)** | **Zero std; 7/8 suites 0 regression** | **4.0/4** | **36.0/38** | **18.0/18** | **10.0/10** | **29.0/30** | **28.0/30** | **13.0 ± 0.0** | *5.0/8* |

---

## 2. Phase 5 Per-Category Forgetting Forensics (Seed 43)

| Phase 5 Category (Total) | `E0` (Frozen E5) | `E1_PureMLM` | `E2_RelReplay` | `E3_Joint` | `E4_PartialFreeze` | Diagnostic Takeaway |
|---|---:|---:|---:|---:|---:|---|
| `non_ratio_symbols` (14) | 14/14 | 12/14 | 13/14 | **14/14** | **14/14** | Untied head (`E3`/`E4`) preserves 100% non-ratio symbols |
| `ratio_vs_time` (5) | 5/5 | **1/5** | **5/5** | **5/5** | **5/5** | Pure MLM destroyed `3:5` vs `3:15` clock disambiguation; replay fully restores it |
| `ratio_multi_op` (5) | 4/5 | **1/5** | **4/5** | 3/5 | **4/5** | Pure MLM collapsed multi-step ratio planning (`-75%`); `E2`/`E4` fully restore it |
| `ratio_vs_decimal` (4) | 4/4 | **2/4** | **4/4** | **4/4** | **4/4** | Fully restored by replay |
| `ratio_vs_division` (5) | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | Preserved across all runs |
| `ratio_with_distractors` (5) | 3/5 | **1/5** | **3/5** | **3/5** | **3/5** | Fully restored by replay |
| `ratio_long_narrative` (4) | 4/4 | 4/4 | 3/4 | 2/4 | **4/4** | `E4` frozen BiGRU preserves long-narrative ratio tracking 100% |
| `ratio_zh_sentence` (6) | 5/6 | 3/6 | 4/6 | 3/6 | **5/6** | `E4` preserves 100% of Chinese ratio reasoning |
| `ratio_en_sentence` (6) | 5/6 | 5/6 | 4/6 | 5/6 | 4/6 | Single 1-question flip accounting for `52/60` vs `53/60` |
| `simple_ratio` (6) | 4/6 | 3/6 | **4/6** | **4/6** | **4/6** | Fully restored |

---

## 3. Root-Cause Dissection of Catastrophic Forgetting & How Each Mechanism Resolved It

Our sequential controlled progression (`E1 -> E2 -> E3 -> E4`) isolated **THREE distinct, measurable forgetting mechanisms** inside E5:

1. **Mechanism 1 — Weight-Tied Softmax & Weight-Decay Embedding Blasting (`E1` & `E2`)**:
   - Because `E5.language_encoder.embedding.weight` had large initial norm (`419.9`, `std = 1.01`), tying `MLMHead` directly to `embedding.weight` + `weight_decay = 0.01` pushed ALL `2,172` rows — including rare task/multi-turn tokens (`<turn_sep>`, `<corr_tag>`, math symbols) — on every step, causing **`embedding` L2 drift `75.39` in `E1` and `61.44` in `E2`**.
   - **Signature**: Severe Legacy Frozen `15Q` collapse (`13/15 -> 7/15` in `E1`, still `8/15` in `E2` even with replay!).
   - **Fix verified in `E3`**: Switching to an **untied full-rank `MLMHead`** + `150`-step head-only warmup + `weight_decay=0.0` + elastic L2 anchor (`1e-4`) slashed embedding drift **14.3×** (`75.39 -> 5.26`), immediately restoring **`Bench B = 29/30`, `Bench C = 28/30`, `Frozen 15Q = 12/15`, and `Phase 2 = 37/38` (beating `E0`!)**.

2. **Mechanism 2 — Downstream Representation Shift (`E1` Operation Selection Collapse)**:
   - Under `E1_PureMLM` (zero replay), `rel_graph`, `span_pointer`, and `exec_cell` stayed frozen while `BiGRU` and `seq_self_attn` drifted (`13.0`), breaking `ratio_vs_time` (`5/5 -> 1/5`) and `ratio_multi_op` (`4/5 -> 1/5`) and crashing `operation_selection` (`95.0% -> 73.3%`).
   - **Fix verified in `E2`**: Interleaving E5 relational/coreference replay (`m13_symrel_train.jsonl`) immediately restored `Studio 4/4`, `Phase 2 36/38`, `Phase 6 18/18`, `CorefSwap 10/10`, `ratio_vs_time 5/5`, and `ratio_multi_op 4/5` (`+20.0 pp` on Phase 5).

3. **Mechanism 3 — Pre-GRU Coreference Pathway Drift (`E3` CorefSwap Dip `10/10 -> 8/10`)**:
   - In `E5`, `coref_in_proj -> BiGRU -> coref_match_gate` encodes the delicate left-vs-right entity order signal. Even with heavy replay in `E3`, updating `BiGRU` (`drift = 9.28`) perturbed 2 of 10 counterfactual entity swaps (`8/10`) and 2 `ratio_long_narrative` items (`2/4`).
   - **Fix verified in `E4_PartialFreeze` (3 seeds `17, 29, 43`)**: Freezing `BiGRU` + `coref_in_proj` + `coref_match_gate` + `rel_graph` + `exec` (`drift = 0.00000`) while training ONLY `embedding` (L2-anchored, `drift = 4.37`) + `seq_self_attn` (`drift = 6.89`, which sits cleanly downstream of `coref_match_gate`) + untied `MLMHead` + replay achieved **0.0 standard deviation across all 3 seeds**: `Phase 5 = 52/60`, `Studio = 4/4`, `Phase 2 = 36/38`, `Phase 6 = 18/18`, `CorefSwap = 10/10`, `Bench B = 29/30`, `Bench C = 28/30`, `Frozen 15Q = 13/15`, AND improved unseen M14 `E2E24` (`17/24 -> 18.0/24`, up to `19/24`).

---

## 4. Separate Historical Diagnostic Check (Recovered User Practical 8Q)

All `E2`, `E3`, and `E4` runs maintained **`5/8`** on the separate recovered user practical queries (`E1` dipped to `4/8` on seed 17). As predicted in Stage 0, the three remaining failures (`涨价 15% -> 68`, `四次测验 -> 63.8`, `红球概率 -> 8`) did NOT magically vanish from Stage 1 MLM alone because they stem from rare Chinese lexical fragmentation (`56%` byte fallback), grounder meta-quantifier extraction (`四次 -> 4.0`), and missing task-planner operations (`probability`), confirming they belong to Stage 2+ rather than Stage 1 MLM.

---

## 5. Immutability SHA-256 Post-Experiment Verification

Verified programmatically in `m14/aggregate_results.py` after all 9 training runs completed:

| Immutable Baseline File | SHA-256 Match vs Stage 0 |
|---|---|
| `m13_rel/checkpoints/E5_CorefCombined-seed43.pt` | **UNCHANGED** (`19d13508...`) |
| `m13_rel/checkpoints/E5_CorefCombined-tokenizer.json` | **UNCHANGED** (`bae4e5c9...`) |
| `m13_rel/checkpoints/E5_CorefCombined-seed43-meta.json` | **UNCHANGED** (`32f61947...`) |
| `m13_rel/data/phase5_independent_symbol_rel_test.json` | **UNCHANGED** (`fc762030...`) |
| `m13/checkpoints/E8_M13BiAttnFlash-seed43.pt` | **UNCHANGED** (`8b715f17...`) |
| `m13/checkpoints/E8_M13BiAttnFlash-tokenizer.json` | **UNCHANGED** (`5819a79d...`) |
