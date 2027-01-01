# M15.14 Phase 1 — Asset Recovery, Integrity & Dataflow Audit

**Date:** `2026-12-06`  
**Compute Profile:** CPU-Only (`CUDA_VISIBLE_DEVICES=""`, `torch 2.15.0`, `torch.cuda.is_available() == False`, `2` CPU cores, `1` PyTorch thread, `3.85 GiB` RAM).

---

## 1. Asset & Checkpoint Integrity Audit (`phase1_audit.json`)

All M15.13 modules (`A`–`F`), evaluation scripts, datasets, and stripped experimental checkpoints are intact on disk, verified by SHA-256 and tensor counts:

| Artifact | Exists | Size (B) | Param / Item Count | Role |
|---|---|---:|---:|---|
| `m15_13/checkpoints/exp_module_a_numeric_role.pt` | Yes | 44,412 | 9,866 | Module A MLP (`NumericRoleClassifier`) |
| `m15_13/checkpoints/exp_module_b_entity_binder.pt` | Yes | 29,482 | 6,210 | Module B MLP (`EntityBindingScorer`) |
| `m15_13/checkpoints/exp_module_c_op_dir.pt` | Yes | 59,012 | 13,578 | Module C MLP (`OperatorAndConditionNet`) |
| `m15_13/checkpoints/exp_module_d_goal_planner.pt` | Yes | 46,969 | 10,580 | Module D MLP (`GoalIntentAndClarifyNet`) |
| `m15_5/checkpoints/M15_5_DualMode-seed43.pt` | Yes | 638,796 | — | Frozen M15.5 DualMode checkpoint |
| `m14/stage2/checkpoints/E5_MicroCoT-seed43.pt` | Yes | 11,244,747 | — | Frozen E5 MicroCoT checkpoint |
| `m14/stage2/checkpoints/stage7_A3_adapter_replay_seed17.pt` | Yes | 4,415,629 | — | Frozen A0 adapter checkpoint |
| `m13_rel/checkpoints/E5_CorefCombined-seed43.pt` | Yes | 6,700,695 | — | Frozen E5 Coref checkpoint |
| `m15_11/m15_11_190q.jsonl` | **No** | — | — | Missing prior to M15.13; never recreated |
| `m15_10/checkpoints/M15_10_H4_s2ft.pt` | **No** | — | — | Missing prior to M15.13; never recreated |

Dataset exposure classification:
- **Training:** `m15_13/data/semantic_training_data.jsonl` (`44`)
- **Previously Exposed Development:** `m15_13/data/semantic_dev_data.jsonl` (`22`), `m15_8/data/m15_8_dev_80q_annotations.jsonl` (`80`)
- **Previously Exposed Diagnostic:** `m15_13/data/semantic_diagnostic_data.jsonl` (`22`), `m15_8/data/m15_8_contrastive_pairs.jsonl` (`400` pairs), `m15_12/data/m15_12_paraphrase_contrast_diag.jsonl` (`48` pairs)
- **Historical Blind Reference (evaluated in M15.12/M15.13):** `m15_8/data/m15_8_blind_250q_annotations.jsonl` (`250`)
- **New M15.14 Sets (to be authored in Phase 4):** `m15_14_dev_40q.jsonl` (`40`), `m15_14_heldout_80q.jsonl` (`80`, sealed until Phase 7)

---

## 2. Actual Module Taxonomy (Neural vs Deterministic vs Hybrid)

Auditing the actual source code rather than module names reveals a critical architectural split:

1. **Module A (`NumericRoleClassifier`) — Hybrid:**
   - *Neural:* 3-layer MLP (`28 -> 96 -> 64 -> [8 role, 2 operand]`, `9,866` params).
   - *Deterministic:* `scan_rich_numeric_spans` regex + hard surface overrides on `f[0..8]` (`pp`, `%`, question index, invoice/code, entity ID, date/time/year).
   - *State/Integration:* In `+A` and `+AB`, replaces filtered spans with literal `"TAG"` before calling deterministic `m15_5_runtime.run_nla`. In `+ABCD`–`+ABCDEF`, populates `SemanticNumericSpan` objects.
2. **Module B (`EntityBindingScorer`) — Hybrid:**
   - *Neural:* Pairwise scorer MLPs (`span_scorer 14->64->32->1` + `target_scorer 10->64->32->1`, `6,210` params).
   - *Deterministic:* `extract_entities` regex/canonicalizer + `detect_ambiguous_reference`.
   - *State/Integration:* In `+AB`/`+ABC`, can short-circuit to `needs_clarification` or single-entity arithmetic; in `+ABCD+`, binds `associated_entity` on spans.
3. **Module C (`OperatorAndConditionNet`) — Hybrid:**
   - *Neural:* 3-head MLP (`32 -> 96 -> 64 -> [31 op, 2 dir, 9 cond]`, `13,578` params).
   - *Deterministic:* Explicit bilingual regex overrides for `PCT_PT_*`, `PCT_TO_TARGET`, `PCT_GAIN_RATE`, `PCT_SHARE`, `RATIO_PART`, `GCD`, `LCM`, `MEDIAN/RANGE/MEAN`, all condition polarities (`if`/`unless`/`>=`/`<=`), and `subtract X from Y` reversal.
4. **Module D (`GoalIntentAndClarifyNet`) — Hybrid:**
   - *Neural:* 3-head MLP (`24 -> 96 -> 64 -> [8 intent, 7 clarify, 5 out_cnt]`, `10,580` params).
   - *Deterministic:* `detect_semantic_clarify` overrides neural `clarify_reason`; regex clause counter sets `goal_cnt`; regex output-selection & `separately|并分别` rules override `predicted_reported_outputs` and `intent`.
5. **Module E (`build_candidate_semantic_ir` + `align_ir_against_text`) — Deterministic-Only:**
   - Composes A–D into `M1513SemanticIR`, validates schema + 6 text-to-plan checks, and runs `_attempt_safe_ir_repair` on 4 issue classes.
6. **Module F (`verify_m1513_ir_f1_f2`) — Deterministic-Only:**
   - Runs F1 mathematical checks (SymPy execution + conservation/unit/div0/bounds) and F2 independent semantic reconstruction (`reconstruct_semantic_expectations`).

---

## 3. Code-Level Findings Discovered During Phase 1 Audit

Two concrete implementation bugs in M15.13's integration layer explain why `+E` and `+F` added virtually no Blind250 gains and why some module paths interfere:
1. **Stale Issue List Bug in `run_full_abcdef` (`m15_13_integrated_eval.py:281`):** When F1+F2 detects an error (`not ver["f1_f2_passed"]`), line 281 calls `_attempt_safe_ir_repair(question, ir, al["issues"])` — passing Module E's *already-handled* `al["issues"]` instead of Module F's `ver["f1_issues"] + ver["f2_issues"]`. Thus Module F cannot trigger any non-div0 repair!
2. **Control-Flow Fallthrough Bug in `build_candidate_semantic_ir` (`m15_13_module_e_alignment.py:253`):** The conditional-branch `if (...)` starts a fresh `if/else` chain rather than `elif` after the 4 special multi-output branches (`area/perimeter`, `gcd/lcm`, `mean/range`, `three squares`), meaning an `area/perimeter` problem with an `if` clause could overwrite `goals`.
3. **`+A` `"TAG"` Prompt Mutation Side-Effect:** Replacing numeric tokens with `"TAG"` inside `+A` changes string spacing/structure fed to `m15_5_runtime.run_nla`, which can both fix distractor leaks and accidentally damage M15.5's pattern matching on valid multi-clause prompts.

---

## 4. Reproduced M15.13 Reference Baseline (`integrated_evaluation_results.json`)

| Evaluation Set | `M15_5` | `+A` | `+AB` | `+ABC` | `+ABCD` | `+ABCDE` | `+ABCDEF` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `m15_13_dev_22` | `0.2727` | `0.3182` | `0.3636` | `0.4545` | `0.5000` | `0.5000` | `0.5000` |
| `m15_13_diagnostic_22` | `0.1818` | `0.1818` | `0.2273` | `0.5000` | `0.7273` | `0.7273` | `0.7273` |
| `m15_8_dev_80q` | `0.1125` | `0.1375` | `0.1375` | `0.1625` | `0.1750` | `0.1875` | `0.1875` |
| `m15_8_blind_250q` | `0.1000` | `0.1480` | `0.1480` | `0.1440` | `0.1520` | `0.1520` | `0.1520` |
| `m15_8_contrastive_400` | `0.2500` | — | — | — | — | — | `0.5875` |
| `m15_12_paraphrase_48` | `0.2083` | — | — | — | — | — | `0.3125` |
