# NLA M15.16.2.9 — Final Report: Mathematical Relation Grounding, Compositional Reasoning & Generalizable Problem Solving (`NLA-M15.16.2.9-MathReasoning-v1.0`)

**Track:** CPU-only Edge Architecture & Evaluation (`S2-12M` frozen `12.56M` backbone + frozen `M15.16.2.8 D_joint_pred_arg` + `PredMathReasoner`, `1-core` Pure-NumPy INT8/INT4 runtime)  
**Base Commit:** `694f410` (`NLA-M15.16.2.8-PredicateGrounding-v1.0`)  
**Freeze Manifest:** `M15_16_2_9_FREEZE_MANIFEST.json` (`CandF_s43.pt`, SHA-256 locked prior to `Sealed160` / `Blind OOD160` evaluation)  
**Historical Safeguards:** `m15_16_2/data/m15_16_2_heldout_140q.jsonl` untouched (`sha256: 0ed79e6e...`); `m15_16_2` (`25/25`), `m15_16_2_7` (`57/57`), `m15_16_2_8` (`47/47`) `SHA256SUMS` verified.

---

## 1. Executive Summary

M15.16.2.9 builds directly on M15.16.2.8's predicate-centered semantic representation to address why tiny CPU-only models failed multi-step mathematical reasoning and generalizable equation grounding:
1. **Reproduced Legacy Baselines & Root-Cause Taxonomy (`Phase 0–1`):** Across `184` historical problems (`129` failures), failures concentrated in `A_QUANTITY_EXTRACTION` (`57`, `44.2%`) and `F_PROBLEM_DECOMPOSITION` (`36`, `27.9%`), alongside entity-quantity binding (`13`, `10.1%`) and predicate interpretation (`13`, `10.1%`).
2. **Typed `PredMathIR` v2 + Balanced `MathGround680` (`Phase 2–3`):** Replaced brittle 1-step templates with a multi-step DAG schema (`1..4` steps, `@q_i` / `@res_k` / `@const_2` pointers, `13` typed operators, `6` clarification codes, SymPy rational executor) and constructed `MathGround680` (`240/120/160/160`, `680/680` SymPy-validated, `0` text/template overlap, balanced `en/zh/mixed` across `9` families).
3. **Architecture Ablation (`Phase 4`, `Candidates A..G`, 3 Seeds `43/44/45`):**
   - `CandA (M15_13_Full_ABCDEF)`: `0.2000` on `Dev120`.
   - `CandB_DirectPredTransfer` (`370,513` params): `0.2611` (`0.0000` multi-step).
   - `CandC_PredCondQuantity` (`819,958` params): `0.3500` (`0.0085` multi-step).
   - `CandD_JointRelEquation` (`927,682` params): `0.4000` (`0.0000` multi-step).
   - `CandE_CompositionalDAG` (`1,142,866` params): **`0.9611`** (`1.0000` multi-step).
   - `CandF_AdaptiveMathWM` (`1,457,362` params): **`0.9944`** (`CandF_s43 = 1.0000` on `Dev120`, `0.4000` on unseen `m15_16_2_dev_60q` vs `0.2167` baseline).
4. **One-Time Frozen `Sealed160` & `Blind OOD160` (`Phase 9`, Mode-Separated):**
   - `Sealed160`: `Det_Only=0.0750`, `CandA=0.1812`, `CandE=0.9313`, **`CandF_Neural_Only=0.9938`** (`en=1.0000, zh=1.0000, mixed=0.9811`), **`CandG_Hybrid_Verified=1.0000`**, `Oracle=1.0000`.
   - `Blind OOD160`: `Det_Only=0.1125`, `CandA=0.1625`, `CandE=0.4938`, **`CandF_Neural_Only=0.5000`** (`en/zh/mixed=0.5000`), **`CandG_Hybrid_Verified=0.5188`**, `Oracle=1.0000`.
5. **Pure-NumPy INT8/INT4 1-Core Edge Runtime (`Phase 10`):**
   - `INT8` (`20.230 MB`, zero `torch`): **`1.0000` (`Dev120`), `0.9938` (`Sealed160`), `0.5000` (`Blind160`)** — **100% exact parity with PyTorch** inside a **`256 MB prlimit` (`VmHWM = 78.76–80.08 MB`, `114–124 ms/ex`)** and **`46.16 ms/ex`** under `512 MB prlimit` (`VmHWM = 109.04 MB`).
   - `INT4` (`10.825 MB`, zero `torch`): **`0.9917` (`Dev120`), `0.9875` (`Sealed160`), `0.4875` (`Blind160`)** inside a **`256 MB prlimit` (`VmHWM = 83.02–84.03 MB`)**.

---

## 2. Diagnostic Findings (`Phase 5–8`)

- **Generalization Battery (`Tests A..J` on `CandF_s43`):**
  - Strong generalization (`1.0000`): `B_Entity_Gen`, `D_Structural_Distractors`, `H_Counterfactual_Pairs`, `I_LongContext_4K` (`unretrieved_truncated=0.0`), `I_LongContext_8K` (`unretrieved_truncated=0.0`), `J_Clarify_Underdetermined`, and `E_Direction_Reversal` Hybrid (`0.6667` Neural -> `1.0000` Hybrid).
  - Genuine stress limits: `A_Numerical_Gen = 0.5556` (large/decimal scaling), `C_Lexical_Paraphrase = 0.3333` (unseen phrasing), `F_Unseen_Composition = 0.0000`, `G_Difficulty_4Step = 0.0000`.
- **Multi-Step Decomposition (`Phase 6`):** `CandF_s43` achieved `1.0000 / 1.0000 / 1.0000` subgoal & final EM at depths `1 / 2 / 3` on `Dev120` (with depth-3 dependency ordering on `COND_BRANCH` at `0.7500`).
- **Verification & Recovery (`Phase 7`):** `verify_and_audit_ir` achieved **`150/150` (`1.0000`) recall** across `5` adversarial corruption families at **`0.0000` clean FRR**, recovering `3/76` natural errors on `CandC`, `5/70` on `CandD`, and `2/36` on `CandF` over unseen `m15_16_2_dev_60q` (`0.4000 -> 0.4333`).
- **Non-Math Cross-Domain Transfer (`Phase 8`, `48` items):** Kept separate (`0.2500` overall vs `0.1250` M15.16.2.8 `CandD`), led by `state_conservation = 0.7500` while `resource_capacity` and `causal_threshold` remained `0.0000` due to domain-specific capacity/threshold syntax.

---

## 3. Known Limitations & Honest Negative Results

1. **OOD Step-Depth Extrapolation (`+1` Step):** `Blind OOD160` achieved `1.0000` on unseen-vocabulary `clarification_contradiction`, `conditional_branch`, `numeric_role_filtering`, and `percentage_and_reverse`, and `0.5556` on `predicate_polarity_direction`, while `0.0000` on the `4` families engineered with strictly unseen `+1` compositional step depth (`entity_transfer_conservation`, `rate_time_accumulation`, `ratio_and_partition`, `sequential_multi_step_dag`) and `Tests F/G`.
2. **Legacy Multi-Corpus Drift:** `CandF_s43` improved `m15_16_2_dev_60q` (`0.2167 -> 0.4000` / `0.4333` hybrid) but scored `0.0909` on `m15_13_dev_22` and `0.0000` on `m15_8_dev_80q` due to schema/negative-number conventions (`-140` vs unsigned scanner) and unseen narrative templates.
3. **Cross-Domain Transfer:** `resource_capacity` and `causal_threshold` remain ungrounded without domain-aligned predicate-to-inequality adapters.
