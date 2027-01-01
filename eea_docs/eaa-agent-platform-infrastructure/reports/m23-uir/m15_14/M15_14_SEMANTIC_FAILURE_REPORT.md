# M15.14 Phase 3 — Semantic Failure Investigation: Sequence vs Independent, Condition Polarity, Output Selection & Blind250 Regressions

**Date:** `2026-12-06`  
**Artifacts:** `sequence_independence_results.json`, `condition_output_results.json`

---

## 1. Sequence vs Independent Regression (`100% -> 67%`): Exact Root Cause

Inspecting all `100` `seq_vs_indep` contrastive pairs (`200` sides) reveals:
- **Aggregate Metrics:** Dependency intent classification `0.8350`, dependency graph exact match `0.5000`, extra edge rate `0.5000/item`, missing edge rate `0.0000/item`.
- **100% of the `33` Pair Regressions (`33/33`)** occur in one exact bucket:
  `mixed | gold_indep=True | pred_intent=single_goal | pred_outs=1` (e.g., `"Compute 34 + 21，并独立算 21 * 4。"`).
- **Earliest Point of Error (Two Coupled Bugs):**
  1. **Module D (`predict_goal_structure`):** Neural `GoalIntentAndClarifyNet` predicts `single_goal`, and deterministic override `r"\bseparately\b|并分别|分别算|独立输出"` misses `"并独立算"`, `"independently"`, `"分别计算"`, and two-question phrasing (`"What is A, and what is B?"`).
  2. **Module E (`build_candidate_semantic_ir`):** When `intent != "independent_parallel"`, the sequential fallback loop enters clause 2 (`"并独立算 21 * 4"`), sees `len(cl_spans) == 2`, and **silently drops clause 2** because its sequential branch only handles `len(cl_spans) == 1`!
- **New Structural Probe Evaluation (`14` handcrafted diagnostic items):**
  - `M15_5`: `4/14 (0.2857)` vs `Full_ABCDEF`: `2/14 (0.1429)` (even though `ABCDEF` got `9/14 = 0.6429` graph exact match).
  - Reverse narrative (`"Multiply the earlier total by 4 after you first add 11 and 9"`), shared intermediate (`si_07`, `si_08`), and 3-op/1-dep (`si_05`, `si_06`) fail because `build_candidate_semantic_ir` assumes strict left-to-right narrative chaining.

---

## 2. Condition Polarity (`0% -> 34%`) & Output Selection (`0% -> 34%`)

### 2.1 Condition Polarity (`66/100` Pair Failures)
Two exact failure mechanisms account for 100% of remaining errors:
1. **Chinese Comma Clause-Split Failure (`66` sides, `33` pairs):** Prompts like `"计算 40+8，若大于 53 则加 16。"` use a Chinese comma `，` between setup and condition. `build_candidate_semantic_ir` splits conditional clauses using `re.split(r"[;；.。]", question)` (omitting `，`), yielding `len(clauses) == 1`, producing `goals = []`, and triggering the empty-plan `CLARIFY(MISSING_INFO)` fallback!
2. **Mixed-Language Operator Misclassification (`33` sides):** On `"Add 34+21；if < 60 加 17。"`, `OperatorAndConditionNet` correctly identifies `IF_LT` (`cond_type`) but misclassifies the short Chinese tail `"加 17"` as `SUB` instead of `ADD`.

### 2.2 Output Selection (`66/100` Pair Failures)
100% of remaining `output_selection` failures occur in two symmetric buckets:
- `zh | exp_outs=2 | pred_outs=1` (`33` sides): e.g., `"先算 40 + 8 并输出，再减 16 输出终值。"`
- `mixed | exp_outs=2 | pred_outs=1` (`33` sides): e.g., `"先算 34 + 21（output），再减 17（output）。"`
- **Root Cause:** Module D's output-count recognizer checks `"report it"`, `"both"`, `"分别"`, missing `"并输出"` and `"（output）"`, so `predicted_reported_outputs` stays `1` and `g1.report_to_user` remains `False`.

### 2.3 New Structural Condition & Output Probes (`12` items)
- `M15_5`: `0/12 (0.0000)` vs `Full_ABCDEF`: **`6/12 (0.5000)`** (`cond_unless`, `cond_at_least`, `cond_at_most`, `cond_not_equal`, `out_final_only`, `out_three_outputs` pass; `out_both_explicit`, `out_supporting_hidden`, `cond_zh_unless`, `out_zh_*` fail).

---

## 3. Earliest-Error Attribution of All `17` `Blind250` Regressions (`M15_5 -> ABCDEF`)

| Earliest Error Stage | Count (`/17`) | Representative Examples |
|---|---:|---|
| `Module_E_build_ir_clause_omission_or_collapse` | **`13`** (`76.5%`) | `m158_b_031` (`What is 31+44, and what is 96-38?`), `m158_b_039` (`Output their sum, mean, and median`), `m158_b_040` (`分别计算...`), `m158_b_042` (`顺便算出...`) |
| `Module_C_op_or_E_arg_order` | **`3`** (`17.6%`) | `m158_b_014` (`先把 300 增加 10%，再从新数里扣掉 50`) |
| `Module_D_E_output_selection_mismatch` | **`1`** (`5.9%`) | Intermediate vs final output selection |

**Conclusion:** The `17` `Blind250` regressions and `33` `seq_vs_indep` regressions share the same architectural root cause: **Module E's `build_candidate_semantic_ir` replaces `M15_5`'s multi-clause parser with a fragile clause-splitting rule chain that drops 2-operand clauses, misses multi-output series, and relies on narrow surface strings in Module D.**
