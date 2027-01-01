# NLA M15.16.2.3 Role-Centered Semantic Grounding — Final Report

**Classification**: **`PARTIAL`**
**Hardware / Accelerator Gate**: Strict CPU-only (`CUDA_VISIBLE_DEVICES=""`, `torch.device("cpu")`, zero GPU/TPU probing or allocation).
**Release Tag**: `NLA-M15.16.2.3-RoleGrounding-v1.0`

---

## Executive Summary

M15.16.2.3 investigated whether compact (`<= 2M` params), role-conditioned semantic grounding heads on **frozen** `S2-12M`, `Exp6`, and `Exp8` encoders solve the passive-voice, recipient-verb, multilingual, and frame-completeness failures left open by M15.16.2.2. Across a newly built zero-leakage benchmark (`Train=480`, `Dev=120`, `Sealed Held-out=200`, `Blind OOD=160` with strictly unseen verb lemmas; `240/240` independent audit pass), **`R1_role_grounding` (`1.83M` params)** achieved major gains in **frame completeness/uncertainty (`0.908–1.000` status macro-F1)**, **directed paraphrase-vs-reversal discrimination (`0.821–0.850` vs `0.59–0.73` baselines)**, **role token F1 (`0.822–0.827` Sealed; `0.869–0.905` on passive `by`-frames)**, and a **+5.0 pp EM / +4.4 pp operator accuracy lift on a 36-step `M15.16.2 Dev60` probe**. However, exact 3-role frame match (`frame_em`) reached only **`0.205–0.305` on Sealed** and **`0.163–0.213` on Blind OOD** (with Chinese `zh frame_em = 0.00–0.22`), warranting an honest **`PARTIAL`** classification rather than `PASS`.

---

## Answers to the 10 Required Research Questions

### 1. Why did M15.16.2.2 fail on passive voice and unseen verb reversals?
In M15.16.2.2 (`phase1_audit.json`), `F_k8` and `H_clause` scored `0.00` `cos_acc` (`margin = -0.440 / -0.412`) on `direction_reversal` and `0.26–0.38` `rev_acc` on `blind160_v2` because: (a) they used **global contrastive cosine pooling without token-level span extraction (`SOURCE`/`THEME`/`DESTINATION`)**, (b) had **no relative-position self-attention** to bind `by`/`from`/`to`/`被` to adjacent noun phrases, and (c) trained on narrow single-verb (`transfers`/`receives`) 81%-English pairs.

### 2. What parts of `M15_16_2_3_FOUNDATION_TRAINING_PROPOSAL.md` were right vs. wrong?
- **Adopted**: Direct pretrained token values (`v = H`, `+15.0 pp` Dev `frame_em` over `v_proj`), 3-encoder fair matrix (`S2-12M` vs `Exp6` vs `Exp8`), and multi-verb balanced EN/ZH/Mixed data.
- **Revised**: Replaced contrastive-only `H2` pooling with explicit `SOURCE`/`THEME`/`DESTINATION`/`PREDICATE` span grounding, frame completeness/uncertainty prediction, and a 1-layer relative-position contextualizer (`+19.2 pp` Dev `frame_em`).
- **Rejected**: Premature `2x T4` full-backbone training and assuming `Exp8` automatically beats `S2-12M`/`Exp6`.

### 3. Does explicit role-conditioned grounding (`SOURCE`, `THEME`, `DESTINATION`, `PREDICATE`) outperform global pooling and M15.16.2.2 baselines?
**Yes — decisively on Dev and relational/uncertainty metrics, with a nuance on Blind span EM:**
- **Dev (`120`, `frozen_s2_12m`)**: `R1` reaches `frame_em=0.3083` (`3-seed mean 0.250`), `core_f1=0.8446`, `status_f1=0.9296`, `rev_disamb_acc=0.8810`, `pair_auc=0.8562` vs `B1_mean_pool` (`0.1667 / 0.8194 / 0.7217 / 0.6310 / 0.5558`) and `B5_m16_2_2_H2` (`0.1167 / 0.7965 / 0.7033 / 0.7857 / 0.6575`).
- **Sealed (`200`)**: `exp6 | R1` reaches `frame_em=0.3050`, `rev_acc=0.8367`, `auc=0.7779` (vs `B1` `0.2050 / 0.7007 / 0.5967`; `B5_H2` `0.1350 / 0.7279 / 0.6269`).
- **Blind OOD (`160`)**: `R1` beats all baselines on `rev_acc` (`0.797–0.850` vs `0.690–0.726`) and `auc` (`0.744–0.824` vs `0.573–0.679`), though `B2_single_attn` edged `R1` on Blind `frame_em` (`0.2375` vs `0.1625–0.2125` `frozen|R1`, `0.1875` `exp8|R1`).

### 4. Which frozen encoder (`S2-12M`, `Exp6`, `Exp8`) is the strongest foundation for role-centered grounding?
- **`frozen_s2_12m`** led on Dev (`frame_em=0.3083`, `core_f1=0.8446`), preserving the cleanest local token features.
- **`exp6_joint_top3`** achieved the highest **Sealed Held-out** exact frame match (**`0.3050`**), highest `pair_auc` (`0.9300` Dev, `0.7779` Sealed, `0.8235` Blind OOD), and highest `rev_disamb_acc` (`0.8367` Sealed, `0.8496` Blind OOD).
- **`exp8_joint_full`** led slightly on token-level `avg_core_f1` (`0.8273` Sealed, `0.8162` Blind OOD among `R1` models) and Blind `R1 frame_em` (`0.1875`). Thus `Exp6` (best relational + Sealed EM) and `S2-12M` (best Dev EM) outperform `Exp8` on structural role grounding.

### 5. Do relative-position attention, span-prior coupling, and `PretrainedValueCrossAttn` (`v = H`) improve generalization?
**Yes — proven by controlled ablations on Dev (`frozen_s2_12m`) and Blind OOD:**
- Removing `RelPosSelfAttnLayer` (`R1_no_relpos`) collapses Dev `frame_em` (`0.3083 -> 0.1167`, **`-19.2 pp`**) and Blind OOD `frame_em` (`0.1625 -> 0.0813`, **`-50%` relative**) while doubling `TRUE_ROLE_SWAP` (`15 -> 34`).
- Replacing direct `v = H` with `v_proj` (`R1_vproj`) collapses Dev `frame_em` (`0.3083 -> 0.1583`, **`-15.0 pp`**).
- Removing `L_rel` (`R1_no_rel_loss`) collapses `pair_auc` (`0.8562 -> 0.5865`, **`-27.0 pp`**) and `rev_acc` (`0.8810 -> 0.7262`).

### 6. How well does the model generalize to unseen passive, recipient-verb, Chinese `把`/`被`, mixed-language, and cross-sentence frames?
- **English passive (`en_passive_by`)**: Strongly improved (`core_f1 = 0.869–0.905` Sealed, `0.866–0.874` Blind OOD; `frame_em = 0.400–0.417` on `exp6 | R1`).
- **Recipient verbs (`en_recipient_verb`)**: `core_f1 = 0.703–0.816` Sealed / `0.744–0.846` Blind, `frame_em = 0.067–0.250` (primary locus of residual `TRUE_ROLE_SWAP`).
- **Mixed-language (`mixed`) & Cross-sentence**: `core_f1 = 0.816–0.884`, `frame_em = 0.059–0.286`.
- **Chinese (`zh`)**: Weakest subset (`core_f1 = 0.59–0.70`, `frame_em = 0.000–0.222` Sealed, `0.000–0.028` Blind OOD).

### 7. Can the model detect missing, ambiguous, or ungrounded roles instead of hallucinating?
**Yes.** Across `COMPLETE`, `MISSING_SOURCE`, `MISSING_DESTINATION`, `AMBIGUOUS`, and `UNRESOLVED_COREF`, `R1` reached **`0.908–0.970` `status_macro_f1` on Sealed (`200`)** and **`0.940–1.000` on Blind OOD (`160`)**, outperforming `B1_mean_pool` (`0.761`/`0.643`) and `B5_H2` (`0.728`/`0.723`).

### 8. Does role-centered grounding measurably help downstream `M15.16.2` on permitted Dev data?
**Yes (provisional 36-step `Dev60` probe; `Held-out140` untouched).** Augmenting `ContextualSemanticNetV2` with frozen `R1_s43` lifted `Dev60` `EM` from `0.1000` to **`0.1500` (`+5.0 pp`)** and `goal_op_acc` from `0.2088` to **`0.2527` (`+4.4 pp`)** (paraphrase category `0.20 -> 0.40`, conditions `0.333 -> 0.500`), while both 36-step runs stayed at `0.0` entity/numeric binding without full downstream training.

### 9. What specific bottlenecks remain (isolated by Phase 4 diagnosis)?
1. **`BOUNDARY_CLIP_RIGHT_ENTITY` (`60/120` Dev errors = `72%` of all errors)**: `R1` localizes the correct entity (`attn = 0.75–0.94`, `0/120` localization misses), yet independent `(start, end)` pointers clip 1–2 BPE subwords on multi-token shared-affix entities (`4.98` BPE tokens EN / `5.52` ZH).
2. **`TRUE_ROLE_SWAP` (`15/120` Dev errors)**: Concentrated in `en_recipient_verb` (`4/9`) and Chinese `从...收到` (`3/8`).
3. **Chinese Backbone Gap**: `S2-12M` (`val_ppl_zh = 623.62`) + 5.5-subword ZH entity fragmentation limits `zh` exact frame EM.

### 10. Are frozen foundations (`S2-12M` / `Exp6` / `Exp8`) sufficient with better pooling/role heads, or is deeper backbone adaptation needed next?
Frozen `S2-12M`/`Exp6` with compact `R1` (`1.83M` params) is **sufficient** for frame-completeness/uncertainty (`0.91–1.00`) and relational directionality (`0.82–0.85`), **but NOT yet sufficient** for exact multi-token span EM (`0.21–0.31`) or Chinese role grounding (`0.00–0.22`). The next step (`M15.16.2.4`) should test **CPU-only CRF-BIO span decoding + top-1 layer `rank=8` bilingual LoRA (`<= 2M` params)** before considering any GPU backbone pretraining.

---

## Classification Rationale: `PARTIAL`

- **Passed**: Zero-leakage 4-split benchmark (`960` examples, `240/240` audit), strict CPU-only compliance, `<= 2M` param role-grounding architecture outperforming all 5 baselines on Dev and on uncertainty/reversal metrics across Sealed & Blind OOD, Phase 4 quantitative failure isolation, downstream `M15.16.2 Dev60` lift, and clean-directory release/recovery.
- **Incomplete**: Exact 3-role `frame_em` (`0.205–0.305` Sealed, `0.163–0.213` Blind OOD) and Chinese `zh` generalization (`0.000–0.222` EM) remain below production target due to shared-affix BPE boundary clipping (`60/120` Dev) and frozen ZH representation limits.
