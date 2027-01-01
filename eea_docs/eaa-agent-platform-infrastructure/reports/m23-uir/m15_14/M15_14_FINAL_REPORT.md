# NLA M15.14 Final Scientific Report — Semantic Generalization, Regression Analysis & Reliable Integration

**Date:** `2026-12-06`  
**Branch:** `arena/ae3c428d-eea`  
**Compute Environment:** Strict CPU-Only (`CUDA_VISIBLE_DEVICES=""`, `torch 2.15.0`, `torch.cuda.is_available() == False`, `2` CPU cores, `3.85 GiB` RAM).  
**Final Classification:** **`PARTIAL`**

---

## 1. M15.13 Baseline Reproduction (`phase1_audit.json`, `paired_transition_results.json`)

All M15.13 evaluation results were reproduced cleanly on the exact surviving checkpoints and datasets:
- `m15_13_dev_22`: `M15_5 = 0.2727` $\rightarrow$ `+A = 0.3182` $\rightarrow$ `+AB = 0.3636` $\rightarrow$ `+ABC = 0.4545` $\rightarrow$ `+ABCD / +ABCDE / +ABCDEF = 0.5000`
- `m15_13_diagnostic_22`: `M15_5 = 0.1818` $\rightarrow$ `+A = 0.1818` $\rightarrow$ `+AB = 0.2273` $\rightarrow$ `+ABC = 0.5000` $\rightarrow$ `+ABCD / +ABCDE / +ABCDEF = 0.7273`
- `m15_8_dev_80q`: `M15_5 = 0.1125` $\rightarrow$ `+A = 0.1375` $\rightarrow$ `+AB = 0.1375` $\rightarrow$ `+ABC = 0.1625` $\rightarrow$ `+ABCD = 0.1750` $\rightarrow$ `+ABCDE / +ABCDEF = 0.1875`
- `m15_8_blind_250q`: `M15_5 = 0.1000` $\rightarrow$ `+A = 0.1480` $\rightarrow$ `+AB = 0.1480` $\rightarrow$ `+ABC = 0.1440` $\rightarrow$ `+ABCD / +ABCDE / +ABCDEF = 0.1520`
- `m15_8_contrastive_400`: `M15_5 = 0.2500` $\rightarrow$ `M15_13_ABCDEF = 0.5875` (`entity_binding = 1.00`, `cond_polarity = 0.34`, `output_selection = 0.34`, `seq_vs_indep = 0.67`).
- `m15_12_paraphrase_48`: `M15_5 = 0.2083` $\rightarrow$ `M15_13_ABCDEF = 0.3125`.

---

## 2. Asset Integrity & Availability (`M15_14_PHASE1_AUDIT.md`)

- All M15.13 modules (`A`–`F`), `m15_13/checkpoints/exp_module_*.pt`, `M15_5_DualMode-seed43.pt`, `E5_MicroCoT-seed43.pt`, `stage7_A3_adapter_replay_seed17.pt`, and `E5_CorefCombined-seed43.pt` are intact and SHA-256 verified.
- `m15_11/m15_11_190q.jsonl` and `m15_10/` were absent from the workspace prior to M15.13 and remain unavailable; no replacement was created.

---

## 3. Actual A–F Data Flow & System Separation

Code inspection established that none of Modules A–D are purely neural and Modules E–F are purely deterministic:
- **Neural-Only Baselines:** `A0_M14_S2_12M_A3_E5` (`Stage2E5IntegratedModel`) and `E5_MicroCoT_seed43` (`M14MicroCoTModel`).
- **Deterministic-Only Baseline:** `M15_5_Deterministic` (`m15_5_runtime.run_nla`).
- **Hybrid Modules A–D:** Compact 28–32-dim MLP classifiers (`NumericRoleClassifier` `9,866` params, `EntityBindingScorer` `6,210` params, `OperatorAndConditionNet` `13,578` params, `GoalIntentAndClarifyNet` `10,580` params) paired with deterministic regex overrides (`f[0..8]` in A, `extract_entities`/`detect_ambiguous_reference` in B, bilingual op/cond/dir overrides in C, `detect_semantic_clarify` + clause splitter in D).
- **Deterministic Modules E–F:** `build_candidate_semantic_ir` + `align_ir_against_text` (E) and `verify_m1513_ir_f1_f2` (F).
- **Critical Integration Bug Found in M15.13:** `run_full_abcdef` (`m15_13_integrated_eval.py:281`) passed stale `al["issues"]` (Module E's issues) instead of `ver["f1_issues"] + ver["f2_issues"]` into `_attempt_safe_ir_repair`, preventing Module F from triggering any non-div0 repair.

---

## 4. Per-Question Paired Transition Analysis (`paired_transition_results.json`)

Aggregate accuracy concealed substantial regressions when `+ABCD` replaced `M15_5_runtime` with `build_candidate_semantic_ir`:

| Dataset ($N$) | `M15_5` $\rightarrow$ `M15_13 ABCDEF` | Repairs ($0\rightarrow 1$) | Regressions ($1\rightarrow 0$) | Retention ($1\rightarrow 1$) | Net Gain | Paired Boot 95% CI | McNemar $p$ (Holm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `m15_13_dev_22` (`22`) | `0.2727 -> 0.5000` | `8` | `3` (`50.0%` of ok) | `3` | `+5` | `[-0.0909, +0.5000]` | `0.2266` (`1.0000`) |
| `m15_13_diag_22` (`22`) | `0.1818 -> 0.7273` | `12` | **`0`** (`0.0%`) | `4` | **`+12`** | `[+0.3182, +0.7273]` | **`0.000488`** (**`0.0034`**) |
| `m15_8_dev_80q` (`80`) | `0.1125 -> 0.1875` | `10` | `4` (`44.4%` of ok) | `5` | `+6` | `[-0.0125, +0.1500]` | `0.1796` (`1.0000`) |
| `m15_8_blind_250q` (`250`) | `0.1000 -> 0.1520` | `30` | **`17`** (**`68.0%`** of ok) | `8` | `+13` | `[+0.0040, +0.0960]` | `0.0789` (`0.4736`) |

---

## 5. Repair and Regression Statistics (Stepwise on `Blind250`)

- **`M15_5 -> +A`:** **`+12` repairs, `0` regressions** (`0.1000 -> 0.1480`, McNemar $p=0.000488$, Holm $p=0.0034$) — the only transition with zero regressions and Holm significance on `Blind250`.
- **`+A -> +AB`:** `0` repairs, `0` regressions.
- **`+AB -> +ABC`:** `+3` repairs, `4` regressions (`wrong_value: 4`, net `-1`).
- **`+ABC -> +ABCD`:** `+18` repairs, **`16` regressions** (`goal_count_mismatch: 11`, `wrong_value: 4`, `execution_failed: 1`, net `+2`, $p=0.864$).
- **`+ABCD -> +ABCDE -> +ABCDEF`:** `0` repairs, `0` regressions on `Blind250`.

---

## 6. Module Ablation and Interaction Analysis (`module_ablation_results.json`)

One-factor Leave-One-Out (LOO) removal from `ABCDEF` established the real module contribution ranking:
1. **Module A (`ABCDEF_no_A`):** Drops `Blind250` `0.1520 -> 0.1000` (`-13`), `Dev80` `0.1875 -> 0.1375` (`-4`), `Diag22` `0.7273 -> 0.5455`, and collapses `Contrastive400` `entity_binding` `1.00 -> 0.00`.
2. **Module C (`ABCDEF_no_C`):** Drops `Blind250` `0.1520 -> 0.1040` (`-12`), `Diag22` `0.7273 -> 0.4545`, `Dev22` `0.5000 -> 0.3636`, and collapses `cond_polarity` `0.34 -> 0.00`.
3. **Module B (`ABCDEF_no_B`):** Essential jointly with A for `entity_binding` (`1.00 -> 0.00`) and `+1` on `Diag22`.
4. **Module D (`ABCDEF_no_D`):** Essential for `output_selection` (`0.34 -> 0.00`) and `seq_vs_indep` (`0.67 -> 0.00`), yet causes `16` regressions on `Blind250` via clause collapse.
5. **Module E (`ABCDEF_no_E`):** `+1` on `Dev80`, `0` elsewhere.
6. **Module F (`ABCDE_no_F`):** `0` net contribution anywhere in M15.13.

---

## 7. Sequence vs Independent Investigation (`sequence_independence_results.json`)

- All `33/33` pair regressions on `m15_8_contrastive_400` (`1.00 -> 0.67`) occurred in one exact bucket: `mixed` independent prompts (`"Compute 34 + 21，并独立算 21 * 4。"`).
- **Cause:** Module D missed `"并独立算"`, predicting `single_goal`; Module E's sequential loop then hit a 2-operand clause (`len(cl_spans) == 2`) and dropped the second goal entirely (`extra_edge_rate = 0.50`, `dep_graph_exact_match = 0.50`).
- On `14` new structural probes (reverse narrative, shared intermediate, 3-op-1-dep, 1-sentence independent), `M15_13` scored `2/14 (0.1429)` vs `M15_5 = 4/14 (0.2857)`.

---

## 8. Condition Polarity Investigation (`condition_output_results.json`)

- `66/100` `cond_polarity` pairs failed in `M15_13` due to: (a) omitting Chinese comma `，` in `re.split(r"[;；.。]", question)` (`66` sides collapsing to empty `goals` $\rightarrow$ spurious `CLARIFY(MISSING_INFO)`), and (b) `OperatorAndConditionNet` misclassifying short mixed `"加 17"` tails as `SUB` (`33` sides).

---

## 9. Output Selection Investigation (`condition_output_results.json`)

- `66/100` `output_selection` pairs failed in `M15_13` because Module D missed `"并输出"` and `"（output）"`, keeping `predicted_reported_outputs = 1` instead of `2`.
- Across `12` new condition/output probes, `M15_5` scored `0/12`, `M15_13` scored `6/12 (0.5000)`, and `M15_14` raised this to `8/12 (0.6667)`.

---

## 10. Semantic Generalization Results (`phase6_experiment_results.json`, `final_heldout_evaluation.json`)

- On `m15_8_contrastive_400`, `M15_14` achieved **`1.0000 (400/400)`** (`entity_binding = 1.00`, `cond_polarity = 1.00`, `output_selection = 1.00`, `seq_vs_indep = 1.00`).
- On `m15_12_paraphrase_48`, `M15_14` reached `0.3542` vs `M15_13 = 0.3125` vs `M15_5 = 0.2083` — showing surface paraphrase variation remains only partially solved (`64.6%` still fail).
- On unseen domains in `m15_14_heldout_80q`, `M15_14_Candidate` reached `0.5500 (44/80)` vs `M15_13 = 0.2875` (`en = 0.6034`, `zh = 0.4375`, `mixed = 0.3333`).

---

## 11. New 120-Question Benchmark Construction & Validation (`m15_14_gold_schema.json`, `m15_14_leakage_audit.json`)

- Manually authored `40` dev (`m15_14_dev_40q.jsonl`) + `80` held-out (`m15_14_heldout_80q.jsonl`) scenarios across completely disjoint semantic families (`all_zero_leakage: true`, `0` duplicates, `0` external overlap, `120/120` SymPy Gold validated).
- `m15_14_heldout_80q.jsonl` was sealed prior to Phase 5 (`SHA-256: 9cd7696592ac098f73227ea4f51c2df4422cc22835d6979addb921ee1fe7a8f1`) and verified intact before its single Phase 7 evaluation.

---

## 12. Alignment and Backward Verification Analysis (`M15_14_VERIFICATION_REPORT.md`)

- **Natural Errors (`Blind250`, `212` failures entering E/F):** M15.13 E/F detected `32/31` errors, executed `1` repair, and fixed **`0` answers** (`13` false alarms on correct candidates).
- **Controlled Error Injections (`dev40`, `172` corruptions + `40` clean negatives):**
  - `F1_Math_Only`: Precision `1.0000`, Recall `0.2035` (`numeric_perturbation = 0.972`, **`0.000`** on all 10 semantic classes), Clean FRR `0.0000`.
  - `F1_F2_M13`: Precision `0.9481`, Recall `0.4244`, Clean FRR `0.1000`.
  - `F1_F2_M14_Independent`: Precision **`0.9515`**, Recall **`0.5698`** (`missing_output: 0.50->1.00`, `missing_goal: 0.471->0.706`, `incorrect_dependency_edge: 0.059->0.529`), Clean FRR `0.1250`.

---

## 13. Controlled Experiments (`phase6_experiment_results.json`)

- **Experiment 1 (`Exp1_M14_ABCD`, CPU multi-seed training of `C_M14` & `D_M14` on `68` independent train items + structural clause-arity IR composer):**
  - `m15_14_dev_40q`: `0.4250 -> 0.6000 (24/40)` (`18` repairs, `1` regression vs `M15_5`, $p = 7.6\times 10^{-5}$).
  - `m15_8_contrastive_400`: `0.5875 -> 1.0000 (400/400)`.
- **Experiment 2 (`Exp2_M14_Pure_ABCDEF`, wired F1+F2_M14 localized repair):**
  - `m15_8_dev_80q`: `0.1875 -> 0.2000 (16/80)` (`+1` net repair over `Exp1`).
  - `m15_14_dev_40q`: `0.6000 (24/40)`. Frozen as `M15_14_Candidate_Exp2` prior to Phase 7.

---

## 14. Final 80-Question Held-Out Results (`final_heldout_evaluation.json`)

Evaluated **once** on sealed `m15_14_heldout_80q.jsonl` (`N = 80`):

| System | Paradigm | Exact Acc | Hits (`/80`) | 95% Wilson CI | Paired vs `M15_5` (`R / Reg / Net`) | McNemar $p$ (Holm) |
|---|---|---:|---:|---:|---:|---:|
| `A0_M14_S2_12M_A3_E5` | Neural-Only | `0.1000` | `8` | `[0.0515, 0.1851]` | — | — |
| `E5_MicroCoT_seed43` | Neural-Only | `0.0000` | `0` | `[0.0000, 0.0458]` | — | — |
| `M15_5_Deterministic` | Deterministic-Only | `0.1750` | `14` | `[0.1072, 0.2726]` | Baseline | — |
| `M15_13_Full_ABCDEF` | Hybrid | `0.2875` | `23` | `[0.1999, 0.3946]` | `19 / 10 / +9` | `0.1360` (`0.2721`) |
| `M15_14_Exp1_ABCD` | Hybrid | **`0.5625`** | **`45`** | `[0.4534, 0.6659]` | — | — |
| `M15_14_Candidate_Exp2` | Hybrid | `0.5500` | `44` | `[0.4412, 0.6542]` | **`33 / 3 / +30`** | **`<1e-6`** (**`<1e-6`**) |

- **Candidate vs `M15_13_Full_ABCDEF` on `Heldout_80q`:** `22` repairs, `1` regression, Net `+21 (+26.25%)`, McNemar $p = 6\times 10^{-6}$, Holm $p = 1.8\times 10^{-5}$.
- **Candidate (`Exp2`) vs `Exp1` on `Heldout_80q`:** `0` repairs, `1` regression (`Net = -1`), proving E+F repair still slightly over-triggers on unseen phrasing.
- **Historical `m15_8_blind_250q` Reference:** `M15_5 = 0.1000 (25/250)` $\rightarrow$ `M15_13 = 0.1520 (38/250)` (`30/17`, $p=0.0789$) $\rightarrow$ **`M15_14_Candidate = 0.1880 (47/250)`** (`32` repairs, `10` regressions, Net `+22`, $p = 0.000941$).
- **ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT:** Gold Semantic IR $\rightarrow$ SymPy on `m15_14_heldout_80q` = **`80/80 (1.0000)`**.

---

## 15. Limitations & Unresolved Problems

Inspection of all `36/80` failures of `M15_14_Candidate` on `m15_14_heldout_80q` (`29` `wrong_value`, `4` `missed_clarification`, `3` `goal_count_mismatch`) highlights three core unresolved weaknesses:
1. **Handcrafted Feature Bottleneck in Modules A & C:** Unseen domain distractors (`"Cold Vault-9"`, `"skip reference log 408"`, `"maximum rated speed 12 mph is unused"`, `"safety valve limit 88"`) and unseen domain operator phrasing (`"emitted 16 pulses per second for 15 seconds"`, `"packed evenly into 18 blister strips"`, `"discarded"`, `"went to raisins"`, `"pumped from"`) fall outside 28–32d regex features and default to `OPERAND` + `ADD`.
2. **Low-Frequency Ambiguity/Contradiction Generalization:** Unseen ambiguity (`0/2`), contradiction (`0/1`), and partial-clarify (`0/1`) phrasings failed on `heldout_80q`.
3. **Complex 3–8 Goal DAGs (`Blind250` `18.80%`):** Multi-clause nested expressions (`12*4`, 4–8 step DAGs) remain beyond deterministic clause splitting.

---

## 16. Answers to Final Scientific Questions (Section 23) & Classification (Section 24)

1. **Does Module A generalize across unseen numeric roles and domains?** **Partially.** It eliminated `Blind250` `QUESTION_INDEX` leaks (`0` regressions in `+A`, $p=0.000488$), yet unseen domain metadata (`Cold Vault-9`, `safety valve limit 88`, `skip reference log 408`) still leaked on `heldout_80q`.
2. **Does Module B genuinely improve unseen entity binding?** **Yes, within multi-entity update/comparative structures** (`1.00` on `entity_binding`), though `heldout_80q` showed unseen verb phrasing (`"pumped from"`) still fails downstream in Module C (`SUB` vs `ADD`) and `"that captain"`/`"that unit"` ambiguity fails in `detect_ambiguous_reference`.
3. **What caused the Sequence vs Independent regression?** Mixed-language independent instructions (`"并独立算"`) missed by Module D, combined with Module E's sequential loop dropping 2-operand clauses (`33/33` pairs). Fixed cleanly (`0.67 -> 1.00`).
4. **Can Module C improve conditions and operators without damaging dependency understanding?** **Yes**, once conditional clause splitting (`;` before `,`/`，`) and clause-arity dependency parsing are separated (`cond_polarity: 0.34 -> 1.00`, `seq_vs_indep: 1.00`), though unfamiliar domain verbs remain limited by handcrafted features.
5. **Does Module D improve full goal completion?** **Partially.** `output_selection` reached `1.00` and `multi_output_parallel`/`independent_parallel` reached `1.00` on `heldout_80q`, yet `Blind250` 3–8 goal DAGs remain at `18.80%`.
6. **Why do E and F produce little extra Blind250 exact-task improvement?** Because `M15_13` had a stale-issue bug (`al["issues"]` passed instead of F's issues) AND detection (`57%–72%`) lacks a general multi-clause semantic repair mechanism (even when wired in `Exp2`, E+F added `+1` on `Dev80` and `-1` on `Heldout_80q`).
7. **Can independent semantic reconstruction detect entity and relationship errors?** **Yes, much better than mathematical checks alone** (`F1_Math_Only` caught `0%` of semantic corruptions vs `F1+F2_M14 = 0.5698` on `dev40` at `0.9515` precision and `0.7175` on `M15.8 330`), yet `relationship_reversal` (`11.1%`) and `operator_substitution` (`20.0%`) remain weak.
8. **Can verification produce successful repairs rather than only detection?** **Not reliably yet.** Heuristic post-hoc AST patching produced `+1` on `Dev80` and `-1` on `Heldout_80q` (`0` repairs, `1` regression).
9. **Which component combination has the best balance between improvement and regression?** **`M15_14_Exp1_ABCD`** (`0.5625` on `heldout_80q`, `0.6000` on `dev_40q`, `1.0000` on `contrastive_400`, `18` repairs / `1` regression vs `M15_5` on `dev40`) with `F1+F2` used as a diagnostic/reranking filter rather than mutating IR post-hoc.
10. **Does the selected candidate outperform the frozen baseline on new held-out tasks?** **Yes, strongly and significantly** (`0.5500` [`Exp2`] / `0.5625` [`Exp1`] vs `M15_5 = 0.1750` [$p < 10^{-6}$], `A0 = 0.1000` [$p < 10^{-6}$], `M15_13 = 0.2875` [$p = 6\times 10^{-6}$]).
11. **Does the result justify further targeted training?** **Yes — specifically replacing handcrafted 28–32d regex features with contextual `S2-12M` subword representations and a pointer-over-`@num_i` Semantic IR decoder**, NOT scaling up the current regex-feature MLPs.
12. **Is formal GPU/TPU training justified, or is more semantic research needed?** **More semantic representation research (and CPU prototyping of contextual span/pointer IR decoding on expanded training sets) is needed BEFORE committing GPU/TPU training** (`M15_15_RESEARCH_PROPOSAL.md`).

### Final Classification: **`PARTIAL`**

Genuine, statistically significant generalization improvements were achieved (`M15_14` doubled `M15_13` on sealed `heldout_80q` from `28.75% -> 55.00%`/`56.25%` and reached `100%` on `contrastive_400` without the `seq_vs_indep` regression), **yet** unseen domain verbs/metadata still cause `45%` error on `heldout_80q`, `Blind250` remains at `18.80%`, and E/F post-hoc repair adds `-1` net regression on held-out tasks.
