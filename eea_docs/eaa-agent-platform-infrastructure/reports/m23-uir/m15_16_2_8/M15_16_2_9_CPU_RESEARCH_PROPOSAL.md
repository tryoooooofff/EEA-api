# NLA M15.16.2.9 — CPU-Only Research Proposal: Open-Vocabulary Compositional Predicate Grounding & Multi-Event Long-Window Co-Training

**Grounded In:** Verified empirical findings from `NLA M15.16.2.8` (`NLA-M15.16.2.8-PredicateGrounding-v1.0`)  
**Target Budget:** `<= 0.1B` (`15M–40M` CPU-trainable / `<= 25 MB` INT4 edge bundle), `1 CPU core`, `<= 256 MB` streaming `VmHWM`

---

## 1. Empirical Gaps Identified in M15.16.2.8

1. **Closed-Set Softmax Failure on Zero-Shot Unseen Verbs (`PredBlind100 OOD-20`):**
   - `CandE/CandF` lifted predicate *span* exact match on completely unseen verbs (`n=75`) from `0.3933 -> 0.6133 / 0.6667` (`0.8319` F1), proving structural span generalization.
   - However, `norm_action_acc` collapsed to `0.0978` and `sense_acc` to `0.0133` because `PredTrain160` covered `13/16` actions and `15/20` senses; closed-set classification logits cannot classify unseen semantic classes.
2. **Short-vs-Long Context Argument Gap (`LongDev120` & `16K/32K`):**
   - Role-locked Adaptive WM preserved `s1_base` entity slots (`src=0.6500, thm=0.6917, dst=0.7917`) and raised `LongDev120 pred_em` (`0.5500 -> 0.6417`) and `32K_stress pred_em` (`0.2500 -> 0.6250`), yet `LongDev120 frame_em` remained `0.2833` because `CandE` argument heads were not co-trained end-to-end on `512`-token distractor-heavy multi-clause windows.
3. **ZH Verb-Particle Boundary Drift (`EN=0.9928` vs `ZH=0.8571` on `PredDev80`; `+4.34%` from `CandF` guard on `Blind100`):**
   - Subword BPE splitting around Chinese resultative/aspectual markers (`至`, `给`, `了`, `到`, `为`) remains a source of 1–2 char span mismatch in neural heads.

---

## 2. Proposed M15.16.2.9 Architecture & Training Directions (CPU-Only)

### Direction A — Open-Vocabulary Prototype & Compositional Verb-Sense Grounding
Replace fixed `Linear(h_sem, 16)` / `Linear(h_sem, 20)` heads with **dual-encoder semantic prototype matching**:
- Encode short bilingual canonical action/sense glosses (`e.g. "grant_access: authorize entity access to resource / 授予访问权限"`) through the frozen `S2-12M` + lightweight `128`-d semantic adapter to generate dynamic prototype embeddings `E_proto`.
- Score `cos(h_sem, E_proto)` with contrastive InfoNCE + margin loss on `PredTrain`, enabling zero-shot generalization to unseen verbs/actions at inference time without retraining.
- Add a **char-offset boundary refinement head** conditioned on UTF-8/character class features (`CJK_verb`, `CJK_prep`, `EN_particle`, `punct`) so neural span heads internalize what `CandF`'s deterministic ZH guard achieved (`+4.34%` OOD).

### Direction B — Joint `512`-Token Multi-Clause Co-Training & Multi-Event WM Composition
- Co-train `PredicateCenteredModel` + `s1_base` adapter (`~1.8M` total trainable params on frozen `S2-12M` or `S2-24M` CPU student) directly on mixed `PredTrain` + `LongTrain` `512`-token windows (`micro_bs=4`, cached `S2` hidden states for `~10–15 min/seed` CPU training).
- Extend `WorkingMemoryState` from single-target `PREDICATE` revision to a **multi-event causal graph (`[EVENT_0..K]`)** where the compatibility verifier checks cross-event entity continuity (`dst(EVENT_i) == src(EVENT_{i+1})`).

### Direction C — Sub-`50 ms` Pure-NumPy Edge Kernel Optimization
- Add **block-packed `int8` dot-product / `uint8` LUT INT4 kernels** in Pure NumPy (avoiding full-matrix float32 expansion inside `EdgeWeightsNP.get`) to target `< 40 ms/ex` even with `cache_dequant=False` inside `<= 64 MB VmHWM`.

---

## 3. Verification & Acceptance Plan for M15.16.2.9
- **3-seed (`43, 44, 45`) CPU protocol** with strict zero-overlap OOD split containing **held-out action/sense classes** (specifically testing zero-shot prototype accuracy `>= 0.65`).
- **Frozen `LongDev120` & `32K_stress` parity:** Target `LongDev120 frame_em >= 0.40` (up from `0.2833`) and `32K_stress pred_em >= 0.75` inside `<= 256 MB prlimit` Pure-NumPy INT8/INT4.
- **`Held-out140` (`0ed79e6e...`) remains untouched.**
