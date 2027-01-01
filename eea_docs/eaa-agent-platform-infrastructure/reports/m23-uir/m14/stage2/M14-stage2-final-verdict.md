# M14 Stage 2 — Report 10: Executive Final Verdict & External GPU Launch Runbook

**Date:** 2026-11-29  
**Branch:** `arena/1b8a78a0-eea` (branched from `main` @ `85669654`)  
**Official Verdict:**  
> **`STAGE2_INFRASTRUCTURE_AND_BRIDGE_VERIFIED_CPU_PILOT_COMPLETE__GPU_PRETRAINING_AND_FULL_22K_BRIDGE_REQUIRED_FOR_FINAL_PROMOTION`**

---

## 1. Executive Bottom Line (Honest, Evidence-Bound Decision)

**Do NOT falsely promote the `0.32M`-token CPU pilot checkpoint to production.** Instead, **ACCEPT and MERGE the complete, end-to-end verified Stage 2 engineering platform**, and execute the single-GPU `50M–150M` token pretraining + full `22,159`-episode `A3` bridge runbook below (~`$0.15–$0.35`, `< 1 hour` on 1× L4 / RTX 4090 / T4) to unlock full Stage 2 language & structured acceptance.

### What Is 100% Completed & Verified Today (`G1–G5 PASS`, `9/9 pytest PASS`)
1. **Honest Compute Feasibility Audit (`Report 2`):** Benchmarked actual sandbox hardware (`2` vCPUs, `0` GPUs, `3.85 GiB` RAM, `1,310 tok/s` on `S2-12M`), proving `50M–150M` token pretraining is mathematically infeasible on 2 CPUs (`10.6–31.8h`) while costing only **`$0.07–$0.33` (`0.16–0.93h`)** on a single external GPU.
2. **Production Bilingual Tokenizer Upgrade (`Report 3`):** Trained & verified symbol-preserving **`S2-12K`** (`V=12,288`) and **`S2-24K`** (`V=24,576`) BPE+byte-fallback tokenizers plus full E5 mapping tables (`1,345` direct + `10,943` compositional). Held-out test byte-fallback collapsed **`33.1×`** (`20.00% → 0.60%`), Chinese token density improved **`1.87×`** (`1.493 → 0.797 tok/char`), `30/30` math symbols remain atomic, and `150/150` roundtrips are lossless.
3. **Scalable Modular Bilingual Encoder (`Report 4`):** Implemented & verified Pre-LN RoPE Bidirectional Transformers **`S2-12M`** (`12.56M` enc / `16.61M` pretrain) and **`S2-24M`** (`23.63M` enc / `30.20M` pretrain) with untied MLM head — passing multi-length (`64/256/512`), zero padding leakage (`0.0`), bidirectionality, 60-step overfit (`9.50 → 0.0039`), and exact reload (`0.0`).
4. **Legal, Audited, Zero-Leakage Bilingual Corpus (`Report 5`):** Built `47,418` clean documents (`18.00M` chars, **`8,808,854` `S2-12K` tokens**, `39.6% ZH / 51.9% EN / 8.6% Mixed`, `96%+` general prose) from 20 license-verified permissive GitHub repos (CC0/MIT/Apache-2.0/CC-BY-4.0/CC-BY-SA) + `14,024` aligned ZH–EN pairs, explicitly rejecting 6 restrictive NC/ARR repos, with `0` split leakage and `0` residual benchmark contamination.
5. **Pretraining Pipeline + Early Anisotropy Collapse Cure (`Report 6`):** Implemented 5-mode symbol-protecting MLM masking (`0` protected/pad leaks) + checkpoint resume + self-supervised SimCSE dropout regularization (`λ = 0.35`). CPU pilot (`316,951` tok) dropped test PPL **`13×`** (`12,645 → 972.7` on 150d / `1163.9` on 300d), lifted Effective Rank **`3.3×`** (`2.18 → 7.23`), and raised Stage 2 RepGeo to **`21/30 (70.0%)`**.
6. **Exact Character-Offset E5 Bridge & Controlled Ablations (`Reports 7 & 8`):**
   - Deterministically reproduced frozen `E5_CorefCombined-seed43.pt` (`190/205`) strictly inside `stage2/reproduced_e5/` with **zero writes** to `m13/`, `m13_rel/`, or `m14/`.
   - Verified **`155/155`** bit-identical E5 token IDs, **`155/155`** unit row-sum alignment matrices, **`388/388`** exact `<num_k>` character-span alignments (across `143/155` length-divergent prompts), and **`19/19`** strictly frozen E5 modules (`0` gradient).
   - Controlled `A0–A4` ablation proved monotonic scaling (`A1: 90/205 → A2: 177/205 → A3: 179/205` with `0.00%` language drift vs `A4: 177/205` with `+4.1%` PPL drift).
   - 3-seed stability (`17, 29, 43`) on winning **`A3_adapter_replay`** achieved **`179.33 ± 0.47 / 205 (94.39% retention)`**, **`CorefSwap = 10.00 ± 0.00 / 10`**, **`Studio = 4.00 ± 0.00 / 4`**, **`Phase 2 = 37.33 ± 0.47 / 38`** (beating A0!), and **`Stage 2 Fresh 24Q = 19.67 ± 0.47 / 24`** (beating A0!).

### What Remains Blocked Solely by External GPU Compute (`G6 PARTIAL`, `G7 BLOCKED`)
- **`G7` (Language Pretraining Scale):** The CPU sandbox only permitted `316,951` MLM tokens (`0.63%` of target `50M`), leaving held-out test PPL (`1163.9` on 300 docs), Stage 2 Cloze (`58/110`), and Paraphrase Retrieval (`R@1 = 3/15`) unconverged.
- **`G6` (Strict `>= 188/205` E5 Zero-Regression Gate):** Our CPU-budgeted bridge used `7,326 / 22,159` (`33%`) of E5's balanced training dataset over the unconverged `0.32M`-token backbone, leaving a `-10.67` gap (`179.33` vs `190`) concentrated in `Phase 5` (`-4.33`), `Bench C` (`-2.67`), and `Frozen 15Q` (`-2.67`).

### Update (2026-11-30): Offline Kaggle 4-vCPU Scaling Milestone (`13.78M` Tokens + `14,997` E5 Episodes)
Executing our offline bundle on Kaggle (`4` vCPUs, `32 GB` RAM, `NO GPU`, `NO Internet`, `artifacts/kaggle_offline_cpu_14m_verified_results.json`) advanced both partial gates substantially with **`pytest 9/9 passed in 3.55s`**:
- **`G7` upgraded from `BLOCKED_BY_COMPUTE_GPU_REQUIRED` → `PARTIAL_KAGGLE_SCALE`:** `13,781,745` verified pretraining tokens (`27.56%` of 50M, `43.5×` sandbox pilot) cut `300`-doc held-out test PPL **`9.45×`** (`1,163.90 → 123.16`), achieved `EN val_ppl = 39.38` (`33.70` at `14.89M` tok), `EffRank = 10.43` (`>10.0` target met), `LOO-1NN = 8/20 (40%)`, and exported **`33.3 MB`** compact `fp16` inference weights.
- **`G6` upgraded from `94.39%` → `PARTIAL_HIGH_RETENTION_97.4_PCT`:** 3-seed `A3_adapter_replay` reached **`186.00 ± 1.63 / 205 (97.38% vs A0 = 191)`** with peak **`seed 17 = 188/205 (98.43%)`**, `CorefSwap = 10/10`, `Studio = 4/4`, and **`Stage 2 Fresh 24Q = 20.67 ± 0.47 / 24`** (beating frozen E5 `19/24` on all 3 seeds), with `0.00%` language backbone drift.
- **Honest Final Verdict:** **`STAGE2_KAGGLE_OFFLINE_SCALE_VERIFIED_HIGH_E5_RETENTION__GPU_50M_150M_PRETRAINING_REQUIRED_FOR_FINAL_PROMOTION`** — full `50M–150M` token single-GPU pretraining remains required to close the final `-3` to `-5` delta on `G6` (`>= 189/205`) and complete `G7` (`>= 50M` tokens).

---

## 2. External Single-GPU Launch Runbook (`< 1 Hour`, `~$0.15–$0.35`)

Run these 3 exact commands on any single NVIDIA GPU (`T4 16GB`, `L4 24GB`, `RTX 4090 24GB`, or `A100`) from `eaa-agent-platform-infrastructure/training/nla/m23-uir/m14/stage2/`:

```bash
# Step 1: Full 150M-Token Bilingual Pretraining (S2-12M + SimCSE, bf16, seq_len=512, ~15-30 min on 1x L4/4090)
# (Or swap --preset s2_24m --tokenizer tokenizers/s2_bilingual_24k.json per configs/gpu_pretrain_s2_24m_150m.json)
python3 stage5_pretrain.py \
  --preset s2_12m \
  --run-name s2_12m_gpu_150m_simcse \
  --device cuda --bf16 \
  --seq-len 512 --batch-size 32 --grad-accum 4 \
  --max-steps 2289 --lr 6e-4 --warmup-steps 150 \
  --simcse-weight 0.35 --eval-every 250 --seed 43

# Step 2: Train A3_adapter_replay Bridge on FULL 22,159 E5 Episodes (3 seeds: 17, 29, 43, ~10 min on GPU)
python3 stage7_integration_ablations.py \
  --train-episodes 22159 --dev-episodes 1235 \
  --a1-epochs 8 --a2-epochs 16 --a3-epochs 12 --a4-steps 200 \
  --primary-seed 43 --extra-seeds 17,29

# Step 3: Run Full Stage 8 Acceptance, Multi-Metric Rep Quality, 8-Suite E5 Regression & SHA-256 Manifest
python3 stage8_full_acceptance.py && pytest -v tests/test_stage2_suite.py
```

*(Note: For full 50M–150M non-repeating token diversity on GPU, expand `data/s2_corpus_train.jsonl` on the unrestricted GPU host by adding permissive HuggingFace/Wikimedia CC-BY-SA/CC0 bilingual prose dumps through `stage4_fetch_and_build_corpus.py`'s exact deduplication, license-gate, and benchmark-decontamination pipeline.)*

---

## 3. Complete Index of All 10 Stage 2 Reports

All 10 Stage 2 reports live in `eaa-agent-platform-infrastructure/reports/m23-uir/m14/stage2/`:

1. `M14-stage1-audit.md` — Stage 0 baseline audit, frozen-file SHA-256 verification, and practical diagnostic separation
2. `M14-compute-feasibility.md` — Stage 1 hardware/network benchmark and CPU-vs-GPU feasibility proof
3. `M14-tokenizer-report.md` — Stage 2 `S2-12K` & `S2-24K` bilingual symbol-preserving tokenizers and E5 mapping tables
4. `M14-encoder-architecture.md` — Stage 3 modular `12M` & `24M` RoPE Bidirectional Transformer verification & public weights audit
5. `M14-language-corpus-report.md` — Stage 4 legal 20-repo bilingual corpus, license audit, hygiene, and verified token counts
6. `M14-pretraining-results.md` — Stage 5 CPU pilot runs, early anisotropy collapse discovery, SimCSE cure, and GPU launch configs
7. `M14-e5-integration-report.md` — Stage 6 isolated E5 reproduction, exact character-offset alignment bridge, and 19-module E5 freeze audit
8. `M14-stage2-ablation-results.md` — Stage 7 controlled `A0–A4` ablations, warm-start manifold-anchoring discovery, and 3-seed stability
9. `M14-stage2-acceptance-report.md` — Stage 8 full acceptance comparison, multi-metric rep quality, 8-suite E5 regression, isolated practical diagnostics, `pytest` audit, and SHA-256 manifest
10. `M14-stage2-final-verdict.md` — Executive final verdict and single-GPU promotion runbook (this document)
