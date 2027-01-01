# M14 Stage 1 — Strategic Recommendation & Answers to the 8 Core Questions

- **Date**: 2026-11-28 (UTC)
- **Evidence Base**: Stage 0 verification (`M14-E5-baseline-verification.md`), Stage 1 corpus audit (`M14-language-corpus-report.md`), Stage 2 frozen benchmarks (`M14-language-generalization-benchmark.md`), Stage 4 controlled pilot across 9 runs (`M14-foundation-pilot-report.md`), and full E5 regression forensics (`M14-E5-capability-regression.md`).

---

## Executive Verdict

- **Do NOT deploy any M14 Stage 1 pilot checkpoint to EAA Studio.** Studio remains cleanly on verified `E5_CorefCombined` (`6ca81f2`).
- **M14 Stage 1 Pilot Status: SCIENTIFICALLY SUCCESSFUL & DIAGNOSTICALLY DECISIVE.**
  - We proved that **`E5_CorefCombined` CAN absorb bilingual MLM foundation pretraining with near-zero capability regression AND positive unseen transfer** when using **`E4_PartialFreeze`** (untied MLM head + head warmup + frozen BiGRU/coref/exec + L2-anchored `embedding` + `seq_self_attn` + relational replay): **3-seed `Phase 5 = 52.0 ± 0.0 / 60`, `CorefSwap = 10/10`, `P6 = 18/18`, `Legacy = 29/30, 28/30, 13/15`, Test PPL `-65.0%` (`468.2 -> 164.1`), Param-Free Polysemy RepGeometry `+13.3 pp` (`65% -> 78.3%`), M14 Acceptance `+7.6 pp` (`66.7% -> 74.3%`), and unseen `E2E24` `+4.2 pp` (`17/24 -> 18.0/24`, up to `19/24`)**.
  - Simultaneously, we proved with hard quantitative evidence **why keeping frozen `T5_symbol_preserving` (`2,172` vocab, `56.45%` ZH byte fallback) and `1.67M` BiGRU capacity hits a hard semantic ceiling (`~53–55%` fine-grained minimal-pair cloze)** — giving an airtight, data-driven specification for **M14 Stage 2**.

---

## Direct Evidence-Based Answers to All 8 Core Questions

### 1. Did pure MLM pretraining (`E1`) improve general language understanding?
**Partially on statistical fluency, NOT on deep semantic generalization — and at catastrophic cost to E5.**
- Across 3 seeds (`17, 29, 43`), `E1_PureMLM` slashed held-out test PPL by **71.3%** (`468.23 -> 134.57 ± 4.71`; non-byte lexical PPL `568.37 -> 197.65 ± 6.03`) and lifted `Lang24` (`15/24 -> 17.7/24`).
- However, on the 150-item fine-grained Language Generalization Benchmark (`A–H`), `E1` did **not** improve contextual PMI (`47.3% -> 47.1% ± 1.7%`) and **degraded** parameter-free representation geometry (`60.0% -> 53.3% ± 3.1%`). This empirically confirms that MLM loss reduction alone is NOT proof of semantic understanding.

### 2. Did pure MLM (`E1`) cause catastrophic forgetting of E5's mathematical, symbolic, relational, or coreference abilities?
**YES — severe, systematic catastrophic forgetting across all 3 seeds (`17, 29, 43`).**
- `Phase 5 60Q`: `53/60 (88.3%) -> 37.7 ± 1.2 / 60 (62.8%)` (**`-25.6 pp`**, with `ratio_vs_time` collapsing `5/5 -> 1/5` and `ratio_multi_op` `4/5 -> 1/5`).
- `Phase 6 18Q`: `18/18 -> 13.7 ± 1.5 / 18` (`-24.1 pp`).
- `CorefSwap 10Q`: `10/10 -> 8.7 ± 0.6 / 10`.
- `Legacy Bench B / C / Frozen 15Q`: `29 -> 22.3`, `28 -> 21.3`, **`13/15 -> 7.0 ± 1.0 / 15` (`-40.0 pp`)**.
- Root causes isolated: (a) weight-tied softmax + AdamW weight decay drove `embedding` L2 drift to `75.8`, blasting rare task/multi-turn tokens; (b) `BiGRU` + `seq_self_attn` drifted (`~12.5`) away from frozen `rel_graph`/`exec_cell`.

### 3. Did relational replay (`E2`), controlled joint training (`E3`), or partial-freezing (`E4`) preserve E5 while gaining language foundation?
**YES — each successive mechanism closed a specific forgetting channel, culminating in `E4_PartialFreeze` on the Pareto knee:**
- **`E2` (+Relational Replay)**: Immediately recovered `Studio 4/4`, `P2 36/38`, `P6 18/18`, `CorefSwap 10/10`, and `+20.0 pp` on Phase 5 (`37 -> 49/60`), while still losing `15Q` (`8/15`) due to weight-tied embedding drift (`61.4`).
- **`E3` (+Untied Head + Head Warmup + L2 Anchor + WD=0)**: Slashed embedding drift **14.3×** (`61.4 -> 5.26`), achieved the **lowest held-out PPL (`107.89`, ZH lex `334.62`)** and **highest `ctx_PMI` (`81/150 = 54.0%`)**, and recovered `Bench B 29/30`, `Bench C 28/30`, `15Q 12/15`, and `P2 37/38` (beating `E0`!), but `BiGRU` drift (`9.28`) still dipped `CorefSwap` to `8/10` and `P5` to `48/60`.
- **`E4_PartialFreeze` (3 seeds `17, 29, 43`, Freeze `BiGRU + coref + rel + exec`, Train `emb + seq_self_attn + untied MLMHead + replay + L2 anchor`)**: Achieved **zero regression across 7/8 historical suites** (`Studio 4/4`, `P2 36/38`, `P6 18/18`, `CorefSwap 10/10`, `B 29/30`, `C 28/30`, `15Q 13/15`) and `52.0 ± 0.0 / 60` on Phase 5, **while cutting Test PPL `-65.0%` (`468 -> 164.1`), boosting parameter-free `RepGeo` (`60.0% -> 66.7%`, polysemy `65% -> 78.3%`), boosting `ctx_PMI` (`47.3% -> 52.7%`), and achieving the highest M14 Acceptance (`74.3%`, up to `37/48 = 77.1%`) with positive transfer on brand-new unseen E2E tasks (`17/24 -> 18.0/24`, up to `19/24`)**.

### 4. Which language capabilities improved, and which remained weak?
- **Improved clearly**:
  - Bilingual held-out token modeling (`ZH` lexical PPL `1174 -> 335` in `E3`, `625` in `E4`; `EN` lexical PPL `421 -> 126` in `E3`, `140` in `E4`; `Mixed` `579 -> 136` in `E3`).
  - Parameter-free contextual polysemy geometry (`Cat B`: `65.0% -> 78.3%` in `E4`).
  - Bilingual code-switching (`Cat F` cloze: `70% -> 86.7%`, `PMI 50% -> 70%`) and symbol/numeric context (`Cat G` PMI: `30% -> 47–60%`).
  - M14 Acceptance unseen E2E coreference/abstention transfer (`ACC_09_4` pears/plums ratio swap & `ACC_12_1` missing-info abstention in `E4`).
- **Remained weak**:
  - Fine-grained syntactic minimal pairs (`Cat C`: `~45–55%`), multi-hop compositional logic (`Cat E`: `~50–55%`), long-context multi-sentence reference (`Cat H`: `~40–55%`), and unseen practical arithmetic/semantic extensions (`涨价 15%`, `四次测验`, `红球概率`).

### 5. Is `E5`'s current `1.67M` parameter scale sufficient for a broad bilingual language foundation, or is scaling required?
**`1.67M` is sufficient to prove architectural compatibility and forgetting-resistant training recipes (`E4`), NOT sufficient for broad bilingual semantic mastery — scaling IS required for Stage 2.**
- E5's entire shared language backbone is only **`647,616` parameters** (`emb_dim=80`, 1-layer BiGRU, 1-layer 4-head self-attention `192-dim`), and protecting coreference in `E4` leaves only `322,368` backbone parameters adaptable.
- Even at `4.6M` E5 tokens (`E3`), the `647K` encoder plateaued at lexical PPL `~165` (`ZH ~335`) and ~`54%` minimal-pair PMI. Broad bilingual semantic competence requires scaling the **language encoder** to **`12M–30M` parameters** (4–6 Transformer layers, `d_model=256–384`) while keeping E5's compact symbolic/relational/coreference execution head modular on top.

### 6. Is `1M` E5 tokens enough for Stage 1 pilot, and what corpus scale is needed for Stage 2?
- **For Stage 1 Pilot**: **YES** — `1,067,883` deduplicated E5 tokens (`922,490` train, `98.62%` verified open-license) cleanly converged all 5 experimental regimes (`E0_probe` through `E4`), clearly separated every causal factor across 3 seeds, and exposed the tokenizer and capacity bottlenecks without wasting compute.
- **For Stage 2 Foundation Scaling**: Target **`50M–200M+` deduplicated bilingual tokens** (still balanced ~45% ZH / ~45% EN / ~10% Mixed, drawn from open-license Wikipedia, OpenWebText/FineWeb-Edu subsets, WuDao/CCI open-license subsets, Tatoeba/OPUS parallel pairs, and technical/procedural/dialogue corpora) — paired with GPU compute and a vocabulary-expanded tokenizer.

### 7. Should tokenizer vocabulary eventually be expanded in M14 Stage 2? What evidence supports it?
**YES — overwhelmingly supported by our hard empirical audit.**
- Frozen `T5_symbol_preserving` (`2,172` vocab) exhibited a **`56.45%` UTF-8 byte-fallback rate on Chinese prose** (`40.71%` on Mixed) and fragmented most general English words into individual ASCII letters (`a, e, i, s, t`).
- This tripled effective Chinese sequence lengths, caused MLM top predictions to collapse toward frequent bytes/letters, and directly inflated Chinese lexical PPL (`335–625`) relative to English (`126–140`).
- **Stage 2 Tokenizer Recommendation**: Expand to **`12,000–24,000` bilingual BPE/Unigram tokens** trained on balanced general ZH/EN/Mixed prose **while strictly preserving all `T5_MATH_SYMBOLS` as atomic tokens, preserving exact `<num_0..7>` grounding, and preserving the 256 UTF-8 byte fallback tokens** (warm-starting existing `2,172` E5 embeddings via exact token-overlap copy + mean-init for new tokens).

### 8. What is the single most justified next milestone after M14 Stage 1?
**M14 Stage 2 — Symbol-Preserving Bilingual Tokenizer Expansion + Modular Pretrained Language Backbone Bridge (GPU-backed):**
1. **Expand tokenizer** `2,172 -> ~16,000` (keeping `T5_MATH_SYMBOLS` atomic + byte fallback + embedding warm-start for existing `2,172` tokens) — eliminating the `56.45%` Chinese byte-shattering bottleneck immediately.
2. **Decouple & scale the language encoder (`12M–24M` 6-layer Transformer/hybrid)** pretrained on `50M–150M` open-license bilingual tokens with span/whole-word MLM + contrastive bilingual alignment, **then attach E5's verified `RelationalSlotGraph` + Pre-GRU/Query-Coreference + `SpanNumberPointer` + Recurrent Executor via a clean projection bridge** using our proven `E3`/`E4` anti-forgetting recipe (untied head, head warmup, L2 anchor, relational replay).
3. **Target the 3 empirically discovered practical gaps** through genuine general linguistic + structural coverage (directional polarity / antonym reasoning, meta-quantifier vs. data-slot grounding disambiguation, and broader everyday quantitative concepts like probability) — evaluated strictly against our frozen M14 benchmarks and untouched historical regression suites.
