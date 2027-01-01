# M15.15 Research Proposal — Learned Semantic Encoders Over `@num_i` Slots & Unbiased Multi-Clause DAG Decoding

**Grounded Strictly in M15.14 Empirical Findings (`2026-12-06`)**

---

## 1. What M15.14 Proved Empirically

1. **Structural Semantic Composition Generalizes When Decoupled from Surface Keyword Traps:**
   - On sealed `m15_14_heldout_80q` (completely disjoint domains & families), `M15_14_Candidate_Exp2` achieved **`0.5500 (44/80)`** vs `M15_13_Full_ABCDEF = 0.2875 (23/80)` (`+22` repairs, `1` regression, McNemar $p = 6\times 10^{-6}$), vs `M15_5 = 0.1750 (14/80)` (`+33` repairs, `3` regressions, $p < 10^{-6}$), and vs `A0 = 0.1000 (8/80)`.
   - On `m15_8_contrastive_400`, fixing Module D/E clause-arity composition lifted overall accuracy from **`0.5875 -> 1.0000 (400/400)`** (`seq_vs_indep: 0.67 -> 1.00`, `cond_polarity: 0.34 -> 1.00`, `output_selection: 0.34 -> 1.00`, `entity_binding: 1.00` retained).
   - On historical `Blind250`, net accuracy rose from **`0.1000` (`M15_5`) / `0.1520` (`M15_13`) -> `0.1880 (47/250)`** (`32` repairs, `10` regressions, $p = 0.000941$).

2. **Two Fundamental Ceilings Still Block Full Generalization (`45%` Failure on `Heldout_80q`, `81.2%` Failure on `Blind250`):**
   - **Ceiling A — Handcrafted 28–32d Feature MLPs + Regex Overrides Fail on Unseen Domain Verbs & Metadata:**
     On `heldout_80q`, `29/36` candidate failures were `wrong_value` caused by unfamiliar domain expressions absent from Module A/C regexes:
     - Unseen distractor/ID labels (`"Cold Vault-9"`, `"skip reference log 408"`, `"maximum rated speed 12 mph is unused"`, `"safety valve limit 88"`, `"last month's draft 240 is irrelevant"`).
     - Unseen operator phrasing (`"emitted 16 pulses per second for 15 seconds"` $\rightarrow$ `MUL`, `"packed evenly into 18 blister strips"` $\rightarrow$ `DIV`, `"discarded"` / `"went to raisins"` / `"pumped from"` $\rightarrow$ `SUB`).
     - Unseen ambiguity/contradiction phrasing (`"that captain"`, `"that unit"`, `"must weigh at least 45 kg and at most 30 kg"`).
   - **Ceiling B — Verification (`E`/`F`) Detects Errors Well (`57%–72%`) Yet Cannot Reliably Repair Unseen Candidates (`0` repairs, `1` regression on `Heldout_80q`):**
     Even after fixing the `M15_13` stale-issue bug, deterministic E+F repair produced `0` extra repairs and `-1` net regression (`0.5625 -> 0.5500`) on `heldout_80q`, confirming that verification alone cannot substitute for genuine semantic parsing when the underlying parser lacks token-level contextual semantics.

---

## 2. Recommended M15.15 Architecture & Research Agenda

### Priority 1 — Replace Handcrafted Regex Feature Vectors in Modules A, B, C, D with Pretrained Subword Contextual Embeddings (`S2-12M` / `E5_CorefCombined`)
- Instead of 28–32 dimensional regex indicator features (which overfit specific domain nouns like `Hall`/`Node`/`ignore`), extract contextual token representations from the frozen `S2-12M` bilingual encoder (`s2_12m_kaggle_14m_infer_fp16.zip`, already in `m14/stage2/`) pooled around each `@num_i` span, entity span, and clause boundary!
- **Why:** Contextual subword representations generalize across `"discarded"`, `"went to raisins"`, `"unloaded"`, `"obsolete weight note"`, and `"unused rated speed"` without listing domain words manually.

### Priority 2 — Learned Pointer-Over-`@num_i` Semantic IR Seq2Seq Decoder (Replacing Deterministic Clause Assembly)
- Train a lightweight bilingual encoder-decoder (`S2-12M` encoder + 2-layer pointer decoder over `[@num_0..@num_k, @res_1..@res_m, GOAL_OPS, COND_TYPES]`) to emit `M1513SemanticIR` directly as a typed DAG!
- This eliminates deterministic clause-split brittleness on `M15.8 Blind250` 3–8 goal nested expressions (`12*4`, inline arithmetic, multi-clause DAGs) while guaranteeing grounded operand pointers.

### Priority 3 — Verification-Guided Candidate Reranking (Beam Selection) Instead of Fragile Rule Patching
- Because M15.14 showed `F1+F2_M14` has **`0.9515` precision** on controlled corruptions yet heuristic post-hoc IR patching risks regressions (`-1` on `heldout_80q`), use `F1+F2` as a **beam reranker / abstention signal** over Top-$K$ pointer-IR candidates rather than an ad-hoc AST mutator.

### Priority 4 — Compute & Training Readiness Gate
- **Keep CPU-only prototyping first** on `M15_13 (44) + M15_14 (24 + dev40 if re-split? NO — keep M15_14_heldout_80q sealed forever!)` + newly authored `300+` multi-domain bilingual IR training scenarios.
- **Authorize formal GPU/TPU training ONLY after** a CPU pointer-IR prototype using `S2-12M` span embeddings beats `M15_14_Candidate` (`0.5500`) cleanly on `m15_14_dev_40q` (`>= 0.75`) AND `m15_8_dev_80q` (`>= 0.45`) without increasing `clean_frr` or regressing `contrastive_400`.
