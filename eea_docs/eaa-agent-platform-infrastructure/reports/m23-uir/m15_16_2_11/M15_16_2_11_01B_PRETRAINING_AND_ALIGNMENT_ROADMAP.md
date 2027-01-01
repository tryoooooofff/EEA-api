# NLA M15.16.2.11 — 0.1B Pretraining, Alignment & Edge Release Roadmap

## Stage 0: `0.1B` Bilingual & Symbolic Pretraining (`2.5B` Tokens)
- **Model**: `104.2M` RoPE + SwiGLU backbone (`d=768, L=14, H=12, V=32768`), context length `2048` (RoPE NTK-extrapolated to `8192` for long-context log retrieval).
- **Objective**: Next-token LM + auxiliary numeric-type/span boundary prediction (`TIME/DATE/ID/FRACTION/RATIO/PCT`).

## Stage 1: Depth-Progressive Compositional `PredMathIR v4` SFT (`450K` Verified Pairs)
- **Epochs 1–2**: Depths `1–3` + `7` cross-domain categories + counterfactual `former/latter` margin loss (`0.5 * cf_cos`).
- **Epochs 3–4**: Depth-balanced sampling (`1..6+`) + Scheduled Sampling (`tf_prob: 0.90 -> 0.15`) + `stop_without_op_leak=True`.
- **Gate**: `MathGen_Dev >= 0.90`, `Depth 4–6 >= 0.75`, `BlindOOD >= 0.65`, `Cross-Domain >= 0.75`.

## Stage 2: SymPy Verifier RL / DPO & OOF Error-Recovery Calibration
- Generate `K=8` candidate DAGs per problem; execute deterministically via `Fraction`/SymPy (`execute_pred_math_ir`).
- Apply DPO/RL over valid vs invalid operator/pointer trajectories, preserving zero heuristic leakage in Neural-Only evaluation.
- Train 3-fold OOF `OOFRecoveryController` for the Hybrid Verifier track (`Track 4`).

## Stage 3: Pure-NumPy / C++ INT8 & INT4 Edge Packaging & CI Gate
- Export to `.npz` / `.gguf`-compatible INT8 & INT4 (`< 100 MB` INT8, `< 55 MB` INT4).
- Mandatory CI Gate: `taskset -c 0 prlimit --as=512MB` (target `< 256 MB` for INT4) with `torch` absent from `sys.modules` and `< 1.0%` EM drop vs FP32.
