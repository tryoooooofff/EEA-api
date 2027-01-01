# M15.3 Architecture & Training Design (`M15_3_ARCHITECTURE_AND_TRAINING.md`)

**Status**: `VERIFIED` (Implemented & smoke-tested in `training/nla/m23-uir/m15_3/`; training results reported separately in `M15_3_REPORT.md`).

---

## 1. Architectural Upgrades Over M15.2 (`3,976,472` Total Parameters)

`M15_3MicroCoTModel` (`m15_3/m15_3_model.py`) warm-starts cleanly from `M15_2_B4` (`3,251,356` params) or `M15_1_A4` / `E5` while adding four targeted structural components (`C1`–`C4`):

### `C1`: `StepAwareCausalLocalizer` + Class-Balanced Localization Loss
- **Motivation from Stage 0 Audit**: M15.2's pooled MLP `loc_step_head` / `loc_type_head` predicted `NONE_VALID` `77.5%` of the time (`macro-F1 = 0.0872`) because it had zero step-span token structure and trained on `82%` `NONE_VALID` rows with unweighted cross-entropy.
- **Design**:
  1. `encode_plan_with_step_spans` segments the Pass-1 `[think]` plan into token indices aligned with steps `1..6` (`step_id_map`).
  2. `FeedbackSeqEncoder` encodes the candidate plan tokens; tokens belonging to each step `s \in \{1..6\}` are pooled into `H \in \mathbb{R}^{B \times 6 \times D}` with learned `step_pos_emb` (missing trailing step `len+1` falls back to `think_vec` so `EARLY_STOP_OR_MISSING_STEP` remains expressible).
  3. **Step-to-Question Cross-Attention** (`MultiheadAttention`, 4 heads) attends each candidate step `H` over relation-grounded question tokens `ep["seq_out"]`, followed by **Causal Step Self-Attention** + FFN across steps `1..6`.
  4. Per-step `step_scorer` scores each active step `1..min(num_steps+1, 6)`, concatenated with `valid_glob_head` (class `0 = NONE_VALID`, class `7 = GLOBAL/ABSTAIN`) to form `step_logits` (`8`-way).
  5. Soft-attention over `H` using `softmax(step_scores)` extracts `h_broken \in \mathbb{R}^{B \times D}`; `type_head` predicts the `17`-class error taxonomy from `[text_ctx, think_vec, h_broken, obs_feat_32d * 3.0]`.
  6. Inverse-sqrt class-weighted cross-entropy (`min_w=0.35, max_w=3.0/3.5`, label smoothing `0.02/0.03`) prevents `NONE_VALID` collapse.

### `C2`: Dependency-Aware Minimal Repair (`m15_3_repair_graph.py`)
- **Motivation**: M15.2 supervised Pass-2 `pass2_ce` on `RETAIN` items (`init_plan == gold_plan`), inducing a Pass-2 copy shortcut, and gave Pass-2 unstructured feedback strings.
- **Design**:
  1. `build_structured_feedback_string` formats `[obs] <fb_*> [loc] <err_sK> <err_*> [/loc] [keep] <prefix steps> [/keep] [broken] <step K> [/broken] [tail] <downstream steps> [/tail] [/obs]`.
  2. `parse_plan_graph` + `downstream_closure(k*)` identify the exact broken step and all transitive `<res_j>` dependents.
  3. **Zero Pass-2 Copy Shortcut**: `pass2_ce` is computed **only** on genuine repair/recovery rows (`rev_action in {"REVISE_PLAN", "EXEC_RECOVER"}` and `init_plan != gold_plan`), with `1.6x` token weights on repaired/downstream steps and `1.0x` on kept prefix steps.
  4. **Initial-Plan Alignment**: `think_vec1` fed into localization and feedback conditioning is computed from `init_cot_ids` (`[think] init_plan [/think]`), matching Pass-1 inference instead of leaking `gold_cot_ids`.

### `C3`: Real Deterministic Execution Feedback (`OBS_FEAT_DIM_3 = 32`) & 5–10 Entity Working Memory
- **32-d Observation Schema** (`m15_3_tools.py`): preserves M15.2's `0..23` dimensions and adds `24..31`: `entity_ge_5_flag`, `entity_count_norm`, `plan_has_broken_res_dep`, `plan_unused_known_ratio`, `negation_cue_flag`, `percent_cue_flag`, `e5_cot_mismatch_mag`, and `trivial_single_step_on_multi_cue`.
- **Working Memory** (`m15_3_working_memory.py`): `M15_3WorkingMemoryState` extends `WorkingMemoryState` with ordinals up to 10th (`fourth..tenth`, `第四..第十`) and entity-scoped multi-turn updates (`"Update Clara to 24"`), preserving unaffected bindings.

### `C4`: Verified-Only Rollback Guard & Dev Calibration
- **Strict Rollback Predicate** (`should_rollback_to_init_m15_3`): eliminates M15.2's `87.8%` wrong-init rollback bug by permitting rollback to Pass-1 **only** when Pass-1 passed expanded `verify_candidate_invariants_m15_3` (including `<res_k>` acyclicity), `init_think_det["ok"]` with zero exec errors, and E5-CoT agreed when both resolved—AND Pass-2 actually degraded verification or failed to revise.
- **Dev Calibration**: sweeps `review_tau` in `[0.35..0.60]` on held-out `m15_3_dev.jsonl` maximizing `acc - 0.35 * false_rev`.

---

## 2. Training Schedule & Loss Formulation (`train_m15_3.py`)

- **Differential Learning Rates**: `e5` backbone at `0.25 * lr` (`1.0e-4`), new/adaptation heads (`step_localizer`, `review_head`, `fb_encoder`, `cot_decoder`, `feedback_proj`) at `lr` (`4.0e-4`), cosine decay with `12%` linear warmup, `weight_decay=1e-2`, grad-clip `1.0`, batch size `32`, `3` epochs.
- **Multi-Task Loss**:
  $$\mathcal{L} = 0.55\,\mathcal{L}_{\text{pass1}} + 1.15\,\mathcal{L}_{\text{pass2\_repair}} + 0.85\,\mathcal{L}_{\text{rev}} + 1.35\,\mathcal{L}_{\text{step}} + 1.45\,\mathcal{L}_{\text{type}} + 0.15\,\mathcal{L}_{\text{E5\_aux}}$$
- **Tokenizer**: `M15_3_MicroCoT-tokenizer.json` extends `M15_2_MicroCoT-tokenizer.json` with `8` tokens (`[keep]`, `[/keep]`, `[broken]`, `[/broken]`, `[tail]`, `[/tail]`, `<fb_depend>`, `<fb_schema>`), warm-starting new rows from semantic anchors while preserving all M13–M15.2 IDs.
