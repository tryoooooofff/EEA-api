# NLA M15.16.2.10 — Final Report: Mathematical Compositional Generalization & Multi-Step Reasoning (`NLA-M15.16.2.10-CompMath-v1.0`)

**Track:** CPU-only Edge Architecture & Evaluation (`S2-12M` frozen `12.56M` backbone + frozen `M15.16.2.8 D_joint_pred_arg` + `CompositionalDAGReasoner`, `1-core` Pure-NumPy INT8/INT4 runtime)  
**Base Commit:** `2cf4075` (`NLA-M15.16.2.9-MathReasoning-v1.0`)  
**Freeze Manifest:** `M15_16_2_10_FREEZE_MANIFEST.json` (`CandE_s44.pt`, `sha256: 778cc6bc4382abb9b32ead17c34e8ada28d18e752e66ac6f4bff572a6214f9be`, frozen on Dev sets prior to any Sealed/Blind evaluation)  
**Historical Safeguards:** `m15_16_2/data/m15_16_2_heldout_140q.jsonl` untouched (`sha256: 0ed79e6eb304c87639fd27da1ebb199c190b9d1c463591eb9439aeb7101752b7`); `m15_16_2` (`25/25`), `m15_16_2_7` (`57/57`), `m15_16_2_8` (`47/47`), `m15_16_2_9` (`66/66`) `SHA256SUMS` all `PASS`.

---

## 1. Executive Summary

M15.16.2.10 targets why M15.16.2.9 (`CandF_s43`) collapsed to `0.0000` on `+1` step depth extrapolation and unseen compositional structures (`CompMath`, `Tests F/G`):

1. **Failure Diagnosis (`Phase 0–1`):** Across `136` M15.16.2.9 compositional failures (all `136` neural, `0` evaluator, `0` deterministic), `88` (`64.7%`) were `D_PLANNING_FAILURE` (fixed `n_steps_head` / step-index memorization failing depth `>= 4`), `41` (`30.1%`) were `A_REL_INTERPRETATION`, and `7` (`5.1%`) were `B_QUANTITY_VAR_BINDING`.
2. **Typed `PredMathIR` v3 & Balanced `CompMath340` (`Phase 2`):** Extended `PredMathIR` to `MAX_Q=12`, `MAX_STEPS=6` with `target_entity` binding and canonical structural `compute_composition_signature()`, and constructed `CompMath340` (`train=120` strictly `Depth <= 3`, `dev=60` `Depth 1..5`, `sealed=80` `Depth 1..4`, `blind_ood=80` `Depth 2..5` with `0` signature overlap against Train/Dev, `340/340` SymPy-verified, balanced `en/zh/mixed`).
3. **Architecture & Training Sweep (`Phase 3`, `Candidates A..E`, 3 Seeds `43/44/45`, `<= 1.5M` params):**
   - `CandA_FlatEquation` (`642,124` params): `MG_Dev120 = 0.4584`, `CM_Dev60 = 0.1166`, `CM Depth>=4 = 0.0000`.
   - `CandB_SeqEquation` (`755,900` params): `MG_Dev120 = 0.9611`, `CM_Dev60 = 0.7111`, `CM Depth>=4 = 0.0000`.
   - `CandC_TypedEquationDAG` (`958,374` params): `MG_Dev120 = 0.9305`, `CM_Dev60 = 0.7500`, `CM Depth>=4 = 0.3056`.
   - `CandD_GoalDirectedDAG` (`1,081,481` params): `MG_Dev120 = 0.9361`, `CM_Dev60 = 0.8000`, `CM Depth>=4 = 0.4722`.
   - `CandE_AdaptiveDAG_VarBind` (`1,356,607` params): `MG_Dev120 = 0.9389`, `CM_Dev60 = 0.7667`, `CM Depth>=4 = 0.4722` (**Frozen `CandE_s44`: `MG_Dev120 = 0.9417`, `CM_Dev60 = 0.8167`**, `by_depth = {1: 0.95, 2: 1.00, 3: 0.6667, 4: 0.50, 5: 0.50}`, **zero-shot depth `4..5` extrapolation from `Depth <= 3` training!**).
4. **One-Time Frozen `Sealed` & `Blind OOD` Evaluation (`Phase 7`, Mode-Separated, `0` Text/Signature Overlap):**
   - `CompMath_Sealed80` (`d=1..4`): `Det_Only = 0.1750`, `M15.16.2.9 CandF_s43 = 0.1625`, **`M15.16.2.10 CandE_s44 = 0.7375`** (`Neural_Only = 0.7375`, `Hybrid_Verified = 0.7375`, `by_depth = {1: 0.8667, 2: 0.9500, 3: 0.5333, 4: 0.4000}`, `Oracle = 1.0000`).
   - `CompMath_BlindOOD80` (`d=2..5`, `0` signature overlap with Train/Dev): `Det_Only = 0.0250`, `M15.16.2.9 CandF_s43 = 0.0000`, **`M15.16.2.10 CandE_s44 = 0.0875`** (`by_depth = {2: 0.0357, 3: 0.1429, 4: 0.1053, 5: 0.0833}`, `Oracle = 1.0000`).
   - `MathGround_Sealed160`: `CandE_s44 = 0.9563` (`CandF_s43 = 0.9938`).
   - `MathGround_BlindOOD160`: `CandE_s44 = 0.5125` Neural / **`0.5312`** Hybrid (`CandF_s43 = 0.5000`, `Det_Only = 0.1125`).
   - `M15_16_2_Heldout140q` (`sha256: 0ed79e6e...` untouched): `Det_Only = 0.0500`, `CandF_s43 = 0.3857`, `CandE_s44 = 0.1786`.
5. **Pure-NumPy INT8/INT4 1-Core Edge Runtime (`Phase 8`, Zero `torch` in `sys.modules`):**
   - `INT8` (`20.170 MB`): **`0.8167` (`CM_Dev60`, 100% PyTorch parity), `0.9417` (`MG_Dev120`, 100% PyTorch parity), `0.7375` (`CM_Sealed80`, 100% PyTorch parity), `0.1250` (`CM_Blind80`)** inside **`256 MB prlimit`** (`VmHWM = 78.85–80.91 MB`, `137–160 ms/ex`; `47.25 ms/ex` cached @ `108.21 MB`).
   - `INT4` (`10.817 MB`): **`0.8000` (`CM_Dev60`), `0.7625` (`CM_Sealed80`), `0.1000` (`CM_Blind80`)** inside **`256 MB prlimit`** (`VmHWM = 82.89–84.23 MB`).

---

## 2. Diagnostic & Verification Findings (`Phase 4–6`)

- **Compositional Generalization Battery (`Phase 4`, `CandE_s44` vs `M15.16.2.9 CandF_s43`):**
  - Gains: `C_Lexical_Paraphrase` (`0.3333 -> 0.5556`), `F_Unseen_Composition` (`0.0000 -> 0.1333`), `E_Direction_Reversal Hybrid` (`0.6667 -> 1.0000`), `D_Structural_Distractors = 1.0000`, `J_Clarify_Underdetermined = 1.0000`.
  - Regressions / limits vs `CandF_s43`: `B_Entity_Gen` (`1.0000 -> 0.6111`), `H_Counterfactual_Pairs` (`1.0000 -> 0.0000` — `H_a` `"former"` passes `SUB(@q0,@q2)`, `H_b` `"latter"` predicts `SUB(@q1,@q2)` instead of `ADD(@q1,@q2)` because `local_op_head` reads `@q1`'s left clause rather than `goal_mask`), `I_LongContext_4K/8K` (`1.0000 -> 0.5000 / 0.6000` due to `08:00` timestamp misclassified as `OPERAND`), `G_Difficulty_4Step` & `G5_Depth5_Chains` (`0.0000`, pointers accurate on `4..5` steps while unseen English verbs such as `"and removes 15"` / `"shared pool"` induce single-step op/reuse errors).
- **Symbolic Verifier & Recovery (`Phase 5`):** `1.0000` (`100%`) detection across all `5` injected compositional error modes (`role_leak 17/17` with `17/17` exact EM repair, `dangling_res 149/149`, `forward_res_cycle 149/149`, `div_zero_const 149/149` with `149/149` `CLARIFY(DIVISION_BY_ZERO)` recovery, `unused_operand_drop 69/69`) at `0.0000` clean false-flag rate on `CM_Dev60`.
- **Cross-Domain & Non-Regression (`Phase 6`):** All `4` upstream `SHA256SUMS` pass (`195/195` files); non-math `48`-item diagnostic yields `0.3125` on `state_conservation` and `0.0000` on `resource_capacity`/`causal_threshold` (`0.1042` overall, kept strictly separate).

---

## 3. Honest Limitations & Next Engineering Priorities

1. **Unseen Composition Signature Generalization (`CompMath_BlindOOD80 = 0.0875`):** Removing position leaks and using step-index-free `continue_head`/`step_report_head` unlocked genuine zero-shot `Depth 4–5` chain extrapolation on `CM_Dev60` (`0.5000`) and `CM_Sealed80` (`0.4000`), but arbitrary novel operator/DAG topologies (`CompMath_BlindOOD80`) still suffer from step-level operator lexical gaps (`local_op_head` unseen English/Chinese triggers) and `reuse_head` over/under-triggering.
2. **Goal-Clause Binding on Two-Entity Transfers (`H_b`):** Coupling `local_op_head` to `goal_mask` ("former" vs "latter") is required so destination questions do not default to `SUB`.
3. **Timestamp Filtering & Legacy Negative Numbers:** `08:00` role classification in `I_LongContext` and negative signed quantities in `m15_16_2_heldout_140q` remain open for M15.16.2.11.
