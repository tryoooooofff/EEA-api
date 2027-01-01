# M15.14 Execution Progress Log

**Date:** `2026-12-06`  
**Execution Policy:** Strict CPU-Only (`CUDA_VISIBLE_DEVICES=""`), zero accelerator access, all frozen M15.5/M15.13 artifacts preserved untouched.

---

## Phase-by-Phase Execution Ledger

1. **Phase 1 — Asset Recovery, Integrity Audit & Dataflow Verification (`COMPLETE`)**
   - Verified CPU-only environment (`2` cores, `3.85 GiB` RAM, `torch 2.15.0`, `torch.cuda.is_available() == False`).
   - Verified SHA-256 hashes, byte sizes, and parameter counts of M15.13 Modules A–F, M15.5, A0, E5_MicroCoT, and E5_CorefCombined; documented missing `m15_10/` and `m15_11/`.
   - Audited Neural vs Deterministic vs Hybrid splits and identified the `run_full_abcdef` stale-issue bug (`al["issues"]` vs `ver["f1_issues"] + ver["f2_issues"]`) and `build_candidate_semantic_ir` `elif` fallthrough bug.
   - Deliverables: `phase1_audit.json`, `M15_14_PHASE1_AUDIT.md`.

2. **Phase 2 — Paired Transition Matrix, Statistical Tests & LOO Ablation (`COMPLETE`)**
   - Computed per-question transitions across all `7` cumulative M15.13 variants (`M15_5` $\rightarrow$ `+ABCDEF`) on `Dev22`, `Diag22`, `Dev80`, `Blind250`, and `Contrastive400`, with Wilson 95% CIs, exact McNemar $p$-values, Holm-Bonferroni corrections, and stratified paired bootstrap CIs.
   - Ran `8` Leave-One-Out (`LOO`) module ablations (`ABCDEF_no_{A,B,C,D,E,F}` + `ABCD`).
   - Deliverables: `paired_transition_results.json`, `module_ablation_results.json`, `M15_14_PAIRED_REGRESSION_REPORT.md`.

3. **Phase 3 — Sequence vs Independent, Condition Polarity & Output Selection Diagnosis (`COMPLETE`)**
   - Isolated exact causes of all `33` `seq_vs_indep` regressions, `66` `cond_polarity` failures, `66` `output_selection` failures, and all `17` `Blind250` regressions; evaluated `14` new structural seq/indep probes and `12` cond/output probes.
   - Deliverables: `sequence_independence_results.json`, `condition_output_results.json`, `M15_14_SEMANTIC_FAILURE_REPORT.md`.

4. **Phase 4 — New Independent 120-Question Evaluation Set (`COMPLETE`)**
   - Manually authored `40` dev (`m15_14_dev_40q.jsonl`) + `80` held-out (`m15_14_heldout_80q.jsonl`) tasks across strictly disjoint semantic families, validated `120/120` via `validate_semantic_ir` and SymPy execution, verified `all_zero_leakage: true`, and sealed `heldout_80q` (`SHA-256: 9cd7696592ac098f73227ea4f51c2df4422cc22835d6979addb921ee1fe7a8f1`).
   - Deliverables: `m15_14_dev_40q.jsonl`, `m15_14_heldout_80q.jsonl`, `m15_14_gold_schema.json`, `m15_14_leakage_audit.json`.

5. **Phase 5 — Alignment & Independent Semantic Reconstruction (`COMPLETE`)**
   - Separated 6-stage natural-error traces (`Dev80`, `Blind250`, `M15.14 Dev40`) from `12`-class controlled error injections (`172` corruptions + `40` clean negatives on `dev40`).
   - Evaluated `F1_Math_Only` vs `F1_F2_M13` vs strengthened `F1_F2_M14_Independent`.
   - Deliverables: `backward_verification_results.json`, `controlled_error_injection_results.json`, `M15_14_VERIFICATION_REPORT.md`.

6. **Phase 6 — Targeted Controlled Experiments 1 & 2 (`COMPLETE`)**
   - Authored independent `m15_14_train_24q.jsonl` (`24/24` validated, zero leakage), trained `exp_m14_module_c.pt` and `exp_m14_module_d.pt` across seeds `{17, 29, 43}`, implemented `Exp1` (structural clause-arity & bilingual dependency/cond/output composition) and `Exp2` (F1+F2 wired repair loop), and froze `Exp2_M14_Pure_ABCDEF` strictly on dev/diagnostic sets.
   - Deliverables: `M15_14_EXPERIMENT_PLAN.md`, `phase6_experiment_results.json`, `m15_14_train_24q.jsonl`, `exp_m14_module_{c,d}.pt`.

7. **Phase 7 — Final Sealed Held-Out Evaluation & Synthesis (`COMPLETE`)**
   - Verified sealed `m15_14_heldout_80q.jsonl` SHA-256 intact and evaluated once across `A0`, `E5_MicroCoT`, `M15_5`, `M15_13_Full_ABCDEF`, `Exp1_M14_ABCD`, and frozen `M15_14_Candidate_Exp2`, plus segregated Oracle Diagnostic (`80/80`) and historical `Blind250` reference.
   - Deliverables: `final_heldout_evaluation.json`, `M15_15_RESEARCH_PROPOSAL.md`, `M15_14_FINAL_REPORT.md`, `final_artifact_manifest.json`.
