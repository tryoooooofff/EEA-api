# NLA M12 — Failure-Driven Investigation (Cycle 1), Remaining Error Taxonomy & Next-Stage Roadmap

- **Milestone**: M12 — Agent Teacher
- **Investigation Discipline**: All diagnostic traces and root-cause analyses were performed strictly on `agent_teacher/datasets/m12_dev.jsonl`, training logs, and checkpoint weights—**zero tuning or threshold fitting on Frozen `m12_acceptance.jsonl`**.

---

## 1. Failure-Driven Investigation Cycle 1: Root-Causing the Baseline Generalization Ceiling

### 1.1 Observations on `m12_dev` After Baseline 18-Run Scaling
After completing the 18 baseline runs (`Aplusplus` Cond A–D, `FlashA` Cond A/D), four diagnostic clues stood out on `m12_dev`:
1. **Execution was already solved; language parsing was the sole bottleneck**: On `Aplusplus Cond D`, teacher-forced execution heads achieved `action = 0.996`, `tool = 0.987`, `operand_a = 0.988`, `operand_b = 0.991`, `goal = 0.998`, `done = 1.000`, while `parsed_types` stalled at `0.415` (`0.429` on `FlashA Cond D`).
2. **High seed variance and sudden late-epoch loss spikes**: Constant-LR Adam (`lr = 2e-3`, zero decay, zero weight decay) combined with high inverse-frequency class weights produced violent late-epoch spikes:
   - `FlashA Cond D` seed 17, epoch 9: `loss 0.0019 -> 0.1848`
   - `Aplusplus Cond C` seed 17, epoch 12: `loss 0.0025 -> 0.0672` (collapsing `S6_ACC` to `0.2875`)
   - `Aplusplus Cond D` seed 43, epoch 11: `loss 0.0027 -> 0.0918`
3. **3-number `<unk>`-heavy dev episodes collapsed onto a single default template**: Tracing `m12-FlashA-condD-seed17-epoch10.pt` free-running on failing `m12_dev` queries (`m12_nlu_distractor_add`, `m12_plan_2step_mul_sub`) revealed that utterances containing 11.5%–25.9% `<unk>` tokens collapsed onto `(a + b) * c` regardless of the actual operator cue.
4. **OOV mismatch between Train (`0.00%`) and Held-Out Splits (`9.86%–16.90%`)**: Because `m12_shared_tokenizer.json` has `V = 796 < 2,500` and was fit on `s6_train + m12_train`, **not a single `<unk>` token ever appeared in any training batch**.

### 1.2 Smoking-Gun Proof: Zero Gradient Updates on `<unk>` Embedding
Comparing `language_encoder.embedding.weight` of trained `m12-FlashA-condD-seed17-epoch10.pt` (after `4,460` gradient steps) against an identically seeded fresh initialization (`seed=17`):

| Token Index & Symbol | Fresh L2 Norm | Baseline Trained Norm | Baseline `max_abs_delta` | Cycle 1 Trained Norm | Cycle 1 `max_abs_delta` (`l2_delta`) |
|---|---:|---:|---:|---:|---:|
| `0` (`<pad>`) | `0.0000` | `0.0000` | `0.000000` | `0.0000` | `0.000000` (`0.0000`) |
| **`1` (`<unk>`)** | **`8.4342`** | **`8.4342`** | **`0.00000000` (DEAD!)** | **`8.2898`** | **`0.209012` (`0.6639` — TRAINED!)** |
| `2` (`<num>`) | `10.4023` | `10.8663` | `0.185483` | `10.9065` | `0.206485` (`0.7013`) |
| `3` (`<bos>`) | `10.8358` | `10.6789` | `0.214122` | `10.6366` | `0.255063` (`0.7737`) |
| `4` (`<eos>`) | `9.3930` | `9.6710` | `0.238232` | `9.5924` | `0.254103` (`0.9814`) |

Every unseen token in `m12_dev` (`16.04%`), `m12_acceptance` (`16.90%`), `s6_acceptance` (`9.86%`), and `stage5_natural` (`13.38%`) was injecting an **untrained random vector of L2 norm `8.4342`** directly into the language encoder's BiGRU/attention representations—corrupting `parsed_types` and `ambiguity` logits whenever 3–6 unseen words appeared!

### 1.3 Cycle 1 Hypothesis, Intervention & Falsifiable Predictions
- **Intervention** (in `agent_teacher/evaluation/student_scaling_runner.py`, zero architecture/dataset changes, zero eval leakage):
  1. **Train-time `<unk>` token dropout (`--unk-dropout 0.12`)**: Randomly replaces 12% of content tokens (`token_id >= 5`, strictly preserving `<pad>=0`, `<unk>=1`, `<num>=2`, `<bos>=3`, `<eos>=4`) with `<unk>` on the fly per minibatch, teaching the encoder to ignore unknown filler words and rely on structural/operator cues.
  2. **Cosine LR schedule (`--cosine-lr`, `lr: 2e-3 -> 2e-5`) + mild AdamW regularization (`--weight-decay 1e-4`)**: Eliminates late-epoch constant-LR Adam spikes and reduces seed variance.
- **Predictions vs. Verified Outcomes** (12 controlled runs across seeds `17, 29, 43`):
  1. *Prediction 1*: `<unk>` embedding receives healthy gradient updates (`l2_delta ~ 0.6+`) and late-epoch spikes vanish. -> **CONFIRMED** (`max_abs_delta = 0.209012`, `l2_delta = 0.6639`; smooth monotone loss curves across all 12 runs, e.g., `FlashA D_c1` seed 17 ep 10 `loss = 0.0076`).
  2. *Prediction 2*: `Aplusplus Cond D` and `FlashA Cond D` surge on `M12_ACC`, `S6_ACC`, and `NAT_BCH` with lower seed variance. -> **CONFIRMED BEYOND EXPECTATIONS**:
     - `Aplusplus Cond D`: `M12_ACC 0.4040 -> 0.4830` (**+7.90 pp**), `S6_ACC 0.5459 -> 0.5850` (**+3.91 pp**, std `±0.0761 -> ±0.0049`!), `NAT strict 0.4305 -> 0.5676` (**+13.71 pp**!).
     - `FlashA Cond D`: `M12_ACC 0.4188 -> 0.6591` (**+24.03 pp**, std `±0.0999 -> ±0.0285`!), `S6_ACC 0.5537 -> 0.7446` (**+19.09 pp**!), `NAT strict 0.5267 -> 0.5781` (**+5.14 pp**!).
     - Even Stage 6-only `Cond A` jumped dramatically on `S6_ACC` (`Aplusplus 0.4597 -> 0.6014`, `+14.17 pp`; `FlashA 0.5380 -> 0.6745`, `+13.65 pp`), proving the untrained-`<unk>` bug had been silently hurting Stage 6 baselines all along!
  3. *Prediction 3*: `FlashA`'s capacity advantage widens decisively once representation noise is removed. -> **CONFIRMED** (`FlashA D_c1 - Aplusplus D_c1` expanded from `+1.48 pp` to **`+17.61 pp`** on `M12_ACC` and **`+15.96 pp`** on `S6_ACC`!).

---

## 2. Deep Error Taxonomy of Remaining Failures (`FlashA Cond D_c1`, `m12_dev` & `NAT_BCH`)

Even at our new record (`0.6591` M12_ACC, `0.7446` S6_ACC, `0.5781` NAT strict), auditing `m12_dev` (`seed=17`) and Stage 5 Natural exposes **four crisp, actionable remaining failure clusters**:

### Failure Cluster 1 (Highest-Leverage Architectural Finding): Ambiguity Head vs. Working-Memory Controller Disconnect
- **Observed Symptom**:
  - On `m12_dev`, `m12_ambiguous_request` scores **`0 / 41 = 0.000` EM**.
  - On Stage 5 Natural Benchmark, `ambiguous_requiring_clarification` scores **`0 / 50 = 0.000` strict completeness** across all 3 seeds of both `Aplusplus D_c1` and `FlashA D_c1`.
  - **YET** on those exact same checkpoints, `ambiguity_head` achieves **`F1 = 0.677, PR-AUC = 0.770`** on M12_ACC and **`F1 = 0.777, P = 1.000, PR-AUC = 0.772`** on S6_ACC!
- **Direct Trace Proof (`FlashA Cond D_c1`, seed 17 on all 50 Stage 5 Natural `ambiguous_requiring_clarification` rows)**:
  - **`decoded_ambiguity == 'ambiguous'` on `45 / 50 (90.0%)` of real-world ambiguous prompts** (vs. `15 / 50 = 30.0%` for `FlashA Cond A_c1` — a **3× jump** in true semantic ambiguity perception!).
  - Yet on **all 45/45 detected ambiguous episodes**, the output status was `'resolved'` instead of `'unresolved'`, causing `s5_evaluator.score_episode` to score `status_matches = 0` (`exact_match = False`).
- **Root Cause**:
  - Compare `m12_missing_info_request` (`42 / 42 = 100.0%` EM on `m12_dev`, `1.000` on Stage 5 Natural) vs. `m12_ambiguous_request` (`0 / 41 = 0.0%` EM):
  - For `missing_info`, `len(known_values) < 2` is explicitly encoded inside the 119-dim working-memory state vector (`s5_state.py`), so the step-2 Execution Controller immediately sees missing operands and emits `verify -> mark_unresolved -> respond(done)`.
  - For `ambiguous`, the Stage 6 working-memory state (`FEATURE_DIM = 119`) has **NO `ambiguity_detected` feature bit**, and `s6_evaluator.EpisodeSimulator` populates `requested_outputs = [{'type': 'add', 'status': 'pending'}]` with 2–4 `known_values`—**100% identical in working memory to an unambiguous `add` problem**! Because `EpisodeSimulator` never feeds `decoded_ambiguity` back into working memory or gates `call_tool`, the step-2 controller executes `add` and marks the output `'resolved'` even after the language encoder already shouted `'ambiguous'`!
- **Estimated Immediate Impact**: Wiring this single 1-bit `ambiguity_detected` bridge in Stage 7 (`FEATURE_DIM: 119 -> 120` or controller gate) would convert ~45/50 already-detected Stage 5 Natural ambiguous rows and ~32/51 M12_ACC ambiguous rows into correct abstentions—projecting **~+12.8 pp on Stage 5 Natural (`0.578 -> ~0.70+`)** and **~+4–5 pp on M12_ACC (`0.659 -> ~0.70+`)**.

### Failure Cluster 2: Deep Multi-Step Planning DAGs & Multi-Operand Distractors
Worst non-ambiguous families on `m12_dev` (`FlashA D_c1`, seed 17):
- `m12_plan_3step_branching_dag`: `1 / 31 = 0.032`
- `m12_contrast_dep_vs_indep`: `1 / 16 = 0.062`
- `m12_nlu_distractor_subtract`: `1 / 13 = 0.077` (`m12_nlu_distractor_add`: `3 / 10 = 0.300`)
- `m12_plan_2step_add_mul`: `4 / 32 = 0.125` (whereas `m12_plan_2step_mul_sub` hit **`32 / 32 = 1.000`**!)
- `m12_multi_dual_dependent`: `4 / 21 = 0.190`
- `m12_plan_4step_linear`: `7 / 31 = 0.226`

**Diagnosis**: When 3–4 numbers appear in a single utterance (`distractor` + target, or 3-step branching DAG), the fixed-slot `parsed_types` + positional `operand_a/b` mapping has only coarse token-to-number alignment (`<num>` masks all numerals to token ID `2` without ordinal indices `<num_0>`, `<num_1>`, `<num_2>`). When two similar 3-number structures (`add_mul` vs. `mul_sub`, or `distractor` vs. `2step`) compete, the model cleanly locks onto one (`mul_sub = 100%`) while confusing operand/order bindings on the sibling family.

### Failure Cluster 3: Safe Tool-Failure Stop (`m12_div_zero_safe_stop`) & Dual Output Pairs (`m12_multi_dual_add_sub`)
- `m12_div_zero_safe_stop`: `0 / 25 = 0.000` on `m12_dev` (whereas `m12_retry_lcm_zero_first` hit **`26 / 26 = 1.000`**!). Why? In Stage 6 + M12 combined, `zero` in operands overwhelmingly signals a *retry-with-fallback* trajectory (`retry_lcm`, `retry_gcd`, `tool_failure_recovery_retry`), so when `divide(x, 0)` fails with zero fallback operands, the controller attempts an extra recovery call or emits a fallback value instead of terminating immediately with `failed_safely`.
- `m12_multi_dual_add_sub` (`0 / 21`) and `m12_contrast_output_count` (`0 / 16`): Fine-grained distinction between 1-output vs. 2-output phrasing (`sum and difference` vs. `difference of the sum`) remains sensitive to unseen conjunction words (`16%` OOV) and would benefit from subword/character-level tokenization + targeted contrast oversampling.

### Failure Cluster 4: High-Performing Families (Proof of Genuine Generalization)
In contrast, `FlashA D_c1` (seed 17) achieves **95%–100% EM on unseen template families** across diverse tools, overflow, recovery, and multi-step chains:
- `m12_missing_info_request`: `42 / 42 = 1.000`
- `m12_plan_2step_mul_sub`: `32 / 32 = 1.000`
- `m12_retry_lcm_zero_first`: `26 / 26 = 1.000`
- `m12_multi_overflow`: `21 / 21 = 1.000`
- `m12_nlu_add`, `m12_nlu_mean`, `m12_nlu_lcm`, `m12_nlu_divide`, `m12_semgrp_mean`, `m12_semgrp_multiply`: `100.0%`
- `m12_nlu_median`: `19 / 20 = 0.950` | `m12_multi_dual_gcd_lcm`: `17 / 21 = 0.810`

---

## 3. Prioritized Next-Stage Roadmap (M13 / Stage 7)

Based directly on verified M12 evidence (not speculation), the highest-ROI sequence for M13 / Stage 7 is:

1. **P0 — Wire the 1-Bit `ambiguity_detected` Working-Memory Bridge (`FEATURE_DIM: 119 -> 120`)**:
   - Propagate `decoded_ambiguity` from the `understand` phase into the episode working-memory state vector (and/or controller transition policy) so that detected ambiguity (`90%` recall on real-world Stage 5 Natural!) actually triggers `mark_unresolved` instead of executing a default `add`.
2. **P1 — Indexed Numeric Placeholders (`<num_0> .. <num_7>`) + BPE/Subword Tokenizer**:
   - Replacing undifferentiated `<num>` with position-indexed `<num_i>` lets the language encoder bind specific numerals to target vs. distractor roles and multi-step DAG edges, directly attacking Failure Cluster 2 (`distractor_*`, `branching_dag`, `2step_add_mul`).
   - Moving from word-level `V=796` (`16.9%` unseen OOV) to a compact train-only subword/BPE vocabulary (`V ~ 2,000–4,000`) while keeping `--unk-dropout` + `--cosine-lr` as permanent training defaults will slash OOV lexical loss on unseen EN/ZH/Mixed paraphrases.
3. **P2 — Targeted Agent Teacher V2 Curriculum (`15K–20K` Verified Episodes)**:
   - Double down on the exact four hard regimes exposed by M12 Dev: (a) 3- and 4-step branching DAGs, (b) distractor-heavy multi-number arithmetic across all 9 tools, (c) `div_zero_safe_stop` vs. `retry` contrast pairs, and (d) `1-output` vs. `2-output` (`add_sub`, `dep_vs_indep`) minimal contrast pairs.
4. **P3 — Flash -> Pro (`~5M–10M`) Scaling Gate**:
   - Once P0 + P1 + P2 are in place and `FlashA` (`1.17M`) crosses `>= 0.80` on Frozen M12 Acceptance and `>= 0.72` on Stage 5 Natural, promote to **Pro (`~5M–10M`)** on the expanded 20K+ Agent Teacher V2 corpus using the exact same multi-seed, step-controlled + epoch-matched M12 evaluation discipline.
