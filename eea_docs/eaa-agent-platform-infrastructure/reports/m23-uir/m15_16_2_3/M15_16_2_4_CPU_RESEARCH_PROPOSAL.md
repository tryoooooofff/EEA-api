# NLA M15.16.2.4 CPU Research Proposal — Closing Span Boundary & Multilingual Role Gaps

## 1. Motivation from M15.16.2.3 Empirical Evidence

M15.16.2.3 (`PARTIAL`) proved that a compact (`1.83M` params) relative-position role-grounding head (`R1_role_grounding`) over frozen `S2-12M`/`Exp6`/`Exp8` solves frame completeness/uncertainty (`0.91–1.00` macro-F1), lifts paraphrase-vs-reversal disambiguation (`0.82–0.85` vs `0.59–0.73` baselines), and achieves strong role F1 (`0.82` Sealed, `0.87–0.91` passive-voice). However, two concrete, cleanly isolated bottlenecks keep exact 3-role frame EM at `0.21–0.31` Sealed / `0.16–0.24` Blind OOD:
1. **`BOUNDARY_CLIP_RIGHT_ENTITY` (`60/120` Dev errors)**: The model already attends to the right entity (`attn ~ 0.75–0.94`), yet clips 1–2 BPE subwords (`"Dome"` vs `"Dome Vega"`, `"穹顶"` vs `"猎户座穹顶"`), especially when two entities in the same sentence share a prefix/suffix.
2. **Recipient-Verb Role Swaps (`7/15` true swaps) & Chinese Frozen Backbone Gap (`zh frame_em = 0.00–0.22`)**: `S2-12M`'s frozen Chinese representations (`val_ppl_zh = 623.62`) fragment Chinese entities into `5.52` BPE tokens and under-differentiate `从...收到` vs `向...发送`.

---

## 2. Proposed CPU-Only Research Program (M15.16.2.4, `<= 2.5M` Trainable Params)

1. **Biaffine Span Scorer + CRF-Constrained BIO Sequence Tagging (`~1.6M` params)**:
   - Replace independent `(start, end)` dot products with a **non-overlapping 4-role BIO sequence head** (`B/I` for `SOURCE, THEME, DESTINATION, PREDICATE` + `O`) scored with a compact linear-chain transition matrix (`13x13` CRF), enforcing that `SOURCE` and `DESTINATION` never overlap or clip mid-word inside a capitalized/ZH noun compound.
2. **Targeted Chinese & Recipient-Verb Contrastive Role Adaptation (Still CPU-Only, Adapter-Only `<= 800K` LoRA/Top-1 Residual)**:
   - Rather than unfreezing all `12.56M` backbone weights, evaluate a compact **top-1 layer LoRA (`rank=8`, `~180K` params)** on frozen `S2-12M` trained jointly on:
     - Bilingual Chinese/Mixed boundary-tagging & `把`/`被`/`从`/`向`/`由` role supervision (`50%` ZH+Mixed batch balancing),
     - Explicit **verb-diathesis minimal pairs** (`A sends X to B` <-> `B receives X from A` <-> `X was sent to B by A` <-> `B从A收到X` <-> `X被A发往B`).
3. **Downstream `M15.16.2` Multi-Step Validation (`Dev60` -> `Held-out140` gated)**:
   - Run a longer `300`-step CPU downstream `M15.16.2` integration check (`entity_binding_acc`, `numeric_grounding_acc`, `dag_goal_count_acc`) once `frame_em >= 0.65` EN and `>= 0.50` ZH are reached on M15.16.2.3 Dev/Blind OOD.

---

## 3. Clear Gate Before Any GPU Escalation
Do **not** escalate to `2x T4` full-backbone retraining unless CPU-only `M15.16.2.4` shows that even with CRF BIO span decoding + `rank=8` top-1 bilingual LoRA (`<= 2M` params), Chinese `val_ppl_zh = 623.62` remains the hard ceiling preventing `zh_core_f1 >= 0.85`.
