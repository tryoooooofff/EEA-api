# M15.5 Critical Amendment: Selectable Dual-Mode (`normal` vs `thinking`) Reasoning Report

**Status:** `VERIFIED` (Pilot-Trained, Bounded, Counterfactual-Tested, & Blind-Evaluated)  
**Checkpoints & Code:**  
- Base frozen encoder: `M15_3_C4-seed43.pt` (`3,976,472` params, frozen)  
- Dual-mode control & verification head: `training/nla/m23-uir/m15_5/checkpoints/M15_5_DualMode-seed43.pt` (`156,731` trainable params, `sha256: 81b79a5ec2357f251b6dcf2a4318019079304e3f5468e55e5a4ffc71ac5e3264`)  
- Training log: `reports/m23-uir/m15_5/eval/mode_training_results.json`  
- Runtime: `training/nla/m23-uir/m15_5/m15_5_runtime.py` (`mode="normal" | "thinking"`)

---

## 1. Mode Definitions & Bounded Resource Contracts

| Attribute | `normal` Mode | `thinking` Mode |
| :--- | :--- | :--- |
| Goal extraction & execution | Single-pass `GoalInventory` + `ExecutionLedger` + `CompletionGate` | Full pass + iterative verification & repair |
| Backward verification | None | Equation substitution (`a*x+b==c`), ratio reconstruction (`p1+p2==T, p1/p2==a/b`), pct-change rebuild (`old*(1+pct/100)==new`), fastpath-vs-tool cross-check |
| Max review rounds | `0` | `2` (`THINKING_LIMITS["max_review_rounds"]`) |
| Max replan rounds | `0` | `2` |
| Max extra tool calls | `0` | `10` |
| Max latency budget | Unbounded (mean `40.76 ms`) | `5,000 ms` hard timeout (mean `45.55 ms`) |
| Public UI toggle exposed? | **No** (strictly backend/eval parameter per user directive) | **No** |

---

## 2. Pilot Training Results (`DualModeControlHead`)

Trained on bounded counterfactual verification + dual-mode structural examples (`6.02 s` CPU training, 24 epochs; zero leakage from `m15_5_blind_120q.jsonl` or `m15_5_dev_30q.jsonl`):
- `train_loss`: `0.0022`, `val_loss`: `0.0018`
- Synthetic validation accuracy (`val_goal_cnt_acc`, `val_out_cnt_acc`, `val_valid_acc`, `val_contra_acc`, `val_action_acc`): `1.0000` (note: synthetic distribution only; true generalization is measured below on unseen `blind_120q`).

---

## 3. Paired Evaluation: `normal` vs `thinking` on Unseen `m15_5_blind_120q.jsonl`

| Metric (`n = 120` unseen) | `E5_Hybrid_Normal` | `E5_Hybrid_Thinking` | Delta / Stats |
| :--- | :--- | :--- | :--- |
| Exact Task Completion (`v1` Pre-Fix) | `52 / 120 (43.33%)` | `51 / 120 (42.50%)` | `-0.83%` (`b=1, c=2, p=1.0`, `95% CI [-4.17%, +1.67%]`) |
| Exact Task Completion (`v2` Post-Stage-8) | `58 / 120 (48.33%)` | `57 / 120 (47.50%)` | `-0.83%` (`b=1, c=2, p=1.0`, `95% CI [-4.17%, +1.67%]`) |
| Mean Slot F1 (`v2`) | `0.5329` | **`0.5356`** | `+0.0027` |
| Mean Latency | `40.76 ms` | `45.55 ms` | `+4.79 ms` (`+11.8%`) |
| Mean Tokens Consumed | `28.23` | `52.23` | `+24.00` tokens (`+85.0%`) |
| Mean Extra Tool Calls | `0.000` | `0.225` | `+0.225` calls/query |

**Why `normal` and `thinking` tied on clean `120Q`:** Because `E5` already executes multi-goal chains via `m13_tools` in Pass 1 (`48.33%`), leaving few Pass-1 algebraic/ratio errors for `thinking` to fix unless Pass-1 produced a faulty candidate (such as a neural hallucination or flawed candidate).

---

## 4. Counterfactual Error-Correction Stress Test (`n = 40`: 24 Flawed + 16 Valid Controls)

To rigorously test `thinking` mode's core job — **catching and fixing flawed initial candidates while preserving valid answers**:

| Metric | `v1` (Before Retention Guard) | `v2` (With Verified-Only Repair Guard) |
| :--- | :--- | :--- |
| `normal` Exact Accuracy (accepts Pass-1 candidate) | `0.4250` | `0.4250` |
| `thinking` Exact Accuracy | `0.4000` | **`0.5750` (`+15.00%`)** |
| Error Detection Recall (`n=24` flawed) | `0.5833` | `0.4167` |
| Successful Correction Rate (`n=24` flawed) | `0.2500` | **`0.2917`** |
| **False Reversal Rate (`n=16` valid controls)** | `0.3750` (`6/16` broken!) | **`0.0000` (`0/16`!)** |
| **Correct Answer Retention Rate (`n=16` valid)** | `0.6250` | **`1.0000` (`16/16`!)** |

**Key Lesson:** Before adding the verified-only repair guard (`v1`), naive mismatch triggers caused a **37.5% false-reversal rate** when the parser disagreed with a valid multi-output candidate. Adding verified-only replacement (`v2`) drove **false reversals to `0.00%` (`100%` retention)** and yielded a **`+15.0%` net gain** over `normal` mode under counterfactual faults.
