# NLA M15.16.2.3 Phase 4 — Passive-Voice & Multilingual Failure Analysis

**Artifacts**: `phase4_dev_failure_diagnosis.json`, `phase3_dev_experiments.json`.

---

## 1. Token-Index Error Stage Attribution on Dev (`n=120`)

Using exact token-interval overlap `[tok_start, tok_end)` rather than substring matching (avoiding false swap labels when paired entities share a prefix/suffix like `"Dome ..."` or `"...穹顶"`), `phase4_dev_failure_diagnosis.json` breaks down the `120` Dev predictions across four models:

| Model | `EXACT_PASS` | `BOUNDARY_CLIP_RIGHT_ENTITY` | `TRUE_ROLE_SWAP` | `PRESENCE_ERR` | `STATUS_ERR` | `LOCALIZATION_MISS` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_mean_pool` | `20 (16.7%)` | `65 (54.2%)` | `20 (16.7%)` | `1 (0.8%)` | `12 (10.0%)` | `2 (1.7%)` |
| `B5_m16_2_2_H2` | `14 (11.7%)` | `64 (53.3%)` | `20 (16.7%)` | `8 (6.7%)` | `13 (10.8%)` | `0 (+1 span miss)` |
| `R1_no_relpos` | `14 (11.7%)` | `61 (50.8%)` | `34 (28.3%)` | `4 (3.3%)` | `6 (5.0%)` | `0 (+1 span miss)` |
| **`R1_role_grounding`** | **`37 (30.8%)`** | **`60 (50.0%)`** | **`15 (12.5%)`** | **`4 (3.3%)`** | **`4 (3.3%)`** | **`0 (0.0%)`** |

---

## 2. Diagnosis of All 7 Failure Hypotheses

### H1. Subject-as-Source Bias (Recipient Verbs & `从...收到`)
- **Finding**: Confirmed as the #1 cause of the remaining `15` `TRUE_ROLE_SWAP` errors in `R1_role_grounding`.
- **Evidence**: `en_recipient_verb` (`4/9` true swaps, `dst_f1 = 0.39`) and `zh_svo` (`3/8` true swaps on `B从A收到X`, `dst_f1 = 0.45`) account for **7 of 15** (`47%`) of all true swaps. Meanwhile, `en_passive_by` dropped to only `1/9` true swap (`em = 0.56`, `dst_f1 = 0.89`) and `zh_ba_bei` had `1/8` true swap (`src_f1 = 0.75`, `dst_f1 = 0.74`).
- **Concrete Example**: `"Dome Orion obtains 12 lenses from Dome Vega."` -> `source_attn = 0.547`, `destination_attn = 0.659`; model swaps/clips `Dome` vs `Dome Vega`.

### H2. Preposition & Passive Attachment (`by`, `from`, `to`, `被`, `把`, `从`, `向`)
- **Finding**: Removing relative-position self-attention (`R1_no_relpos`) **more than doubles `TRUE_ROLE_SWAP` from `15` to `34` (`+127%`)** and collapses `en_active_svo`/`en_passive_by`/`en_recipient_verb` exact match (`37 -> 14` on Dev; `16.25% -> 8.13%` on Blind OOD).
- **Conclusion**: Relative-distance attention bias (`[-24..+24]`) is essential for preposition-to-NP attachment on frozen `S2-12M` features.

### H3. Verb Semantics vs Grammatical Subject (`S2-12M` vs `Exp6` vs `Exp8`)
- **Finding**: `frozen_s2_12m` preserves the sharpest local token boundaries on Dev (`0.3083` vs `0.1667` `exp6` / `0.2333` `exp8`), whereas `exp6_joint_top3` achieves the best paraphrase-vs-reversal separation (`pair_auc = 0.9300` Dev, `0.8235` Blind OOD) and Sealed EM (`0.3050`).

### H4. Role Attention Localization vs Span Boundary Extraction (`60 / 120` Errors!)
- **Finding**: **This is the single largest bottleneck (`72.3%` of all `R1` errors!).**
- **Evidence**: `R1` achieves `source_attn = 0.75` and `destination_attn = 0.74` (`ROLE_LOCALIZATION_MISS = 0/120`!), yet `60/120` predictions clip 1–2 BPE subwords off the correct multi-token entity:
  - `"12 lenses was sent to Dome Orion by Dome Vega."` -> Gold: `dest='Dome Vega'/'Dome Orion'`, Pred: `src=' Dome Vega'`, `dest=' Dome'` (`attn=0.565`).
  - `"织女星穹顶把12枚镜片发送给了猎户座穹顶。"` -> Gold: `dest='猎户座穹顶'`, Pred: `src='织女星穹顶' (attn=0.939)`, `dest='穹顶' (attn=0.775)`.
- **Root Cause**:
  1. Earlier before detaching `p_span`, `L_rel` actively pushed boundary heads to drop shared prefixes (`'Dome'`, `'Tower'`, `'穹顶'`) because `e_src - e_dst` cancels shared words! Detaching `p_span` fixed part of this (`0.10 -> 0.3083`).
  2. Even with `p_span.detach()`, entities average `4.98` BPE tokens in EN/Mixed and `5.52` BPE tokens in ZH, and bilinear `start`/`end` dot products still clip shared-affix BPE pieces when the same prefix/suffix appears twice in one sentence.
  3. Testing `R2_attn_conv_span` (adding `Conv1d(k=5)` directly over `role_attn` contours) lifted `destination_em` (`0.3833 -> 0.4833`, `+10.0 pp`) and `mixed` (`0.333 -> 0.417`), confirming boundary contour awareness directly attacks this failure mode, though `source_em` dipped (`0.683 -> 0.592`, net `frame_em = 0.2417`).

### H5. Chinese & Mixed-Language Grounding Gap (`S2-12M` Backbone Deficit)
- **Finding**: On `R1`, Dev `zh` `frame_em = 0.038` (`core_f1 = 0.743`) vs `en` `frame_em = 0.390` (`core_f1 = 0.874`) and `mixed` `frame_em = 0.333` (`core_f1 = 0.860`). On Sealed (`exp6 | R1` reached `zh em = 0.222`) and Blind OOD (`zh em = 0.000–0.028`), Chinese trails English sharply.
- **Root Cause**: `S2-12M` has `val_ppl_zh = 623.62` (vs `en = 61.55`) and splits Chinese domain entities into character-level BPE pieces (`5.52` tokens/entity), weakening frozen hidden-state boundary cues.

### H6. Surface Lexical Shortcuts vs True Structure
- **Finding**: `B1_mean_pool` and `B5_m16_2_2_H2` achieve `core_f1 = 0.79–0.82` on familiar EN structures yet collapse on `rev_disamb_acc` (`0.631` `B1` Dev) or `status_f1` (`0.703` `B5`), whereas `R1` uses relative preposition binding and reaches `0.881` Dev / `0.823–0.850` Sealed+Blind `rev_disamb_acc`.

### H7. Frame Composition vs Span Boundary Extraction
- **Finding**: Directed frame composition (`z_frame` `rev_disamb_acc = 0.82–0.88`) and frame-completeness prediction (`status_macro_f1 = 0.91–1.00`) succeed **even when BPE boundaries clip 1 subword** (`frame_em = 0.21–0.31`), proving the bottleneck is fine-grained frozen BPE span decoding + recipient-verb / Chinese backbone alignment, not failure of the role-centered representation itself.
