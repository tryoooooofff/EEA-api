# M14 Stage 2 — Stage 5: Bilingual Language Pretraining Verification Pilots & GPU Scaling Plan

**Completed At (UTC):** `2026-11-29T16:46:00Z`  
**Pretraining Code:** `training/nla/m23-uir/m14/stage2/stage5_pretrain.py` + `s2_masking.py` + `s2_lang_eval.py`  
**External GPU Configs:** `configs/gpu_pretrain_s2_12m_150m.json`, `configs/gpu_pretrain_s2_24m_150m.json`  
**Run Artifacts:** `artifacts/stage5_s2_12m_smoke_20steps.json`, `stage5_s2_12m_smoke_resume_25steps.json`, `stage5_s2_24m_cpu_pilot_150steps.json`, `stage5_s2_12m_cpu_pilot_mlm_only.json`, `stage5_s2_12m_cpu_pilot_mlm_simcse.json`

---

## 1. Explicit Scope & Honesty Declaration

**HARDWARE MODE: `CPU_VERIFICATION_PILOT_NOT_50M_SCALE`**  
Per Stage 1 Compute Audit (`M14-compute-feasibility.md`), this sandbox has **0 GPUs** and `2` vCPUs. All Stage 5 runs below are **real PyTorch training runs on real Stage 2 bilingual corpus data (`s2_corpus_train.jsonl`, 71,581 document-bounded windows)**, explicitly labeled as **CPU verification pilots (`15K–317K` verified token passes)**. We do **not** claim completion of `50M–150M` token pretraining, and we do **not** treat lower perplexity at `0.32M` tokens as proof of converged language understanding.

---

## 2. Symbol-Protecting 5-Mode Bilingual Masking Audit

Every training sequence was masked deterministically via `s2_masking.py` across 5 bilingual modes (verified counts on the 400-step `S2-12M` runs across `3,200` sequences):
- `random_token`: `831` (`26.0%`)
- `span_mask` (length `2–4`): `754` (`23.6%`)
- `zh_whole_word` (contiguous CJK spans): `658` (`20.6%`)
- `en_whole_word` (full `▁`-delimited English words): `628` (`19.6%`)
- `mixed_boundary` (EN↔ZH script-transition spans): `329` (`10.3%`)
- **Zero-Leakage Invariant (`verify_zero_masking_leakage`):** `leaked_protected = 0`, `masked_on_pad = 0`, `80/10/10` corruption verified (`pass = True` on every run). All 43 atomic math/currency/unit symbols (`T5_MATH_SYMBOLS` superset) and E5 specials `<num_0..7>` remain 100% uncorrupted.

---

## 3. Staged CPU Pretraining Pilot Results (Real Data, Exact Verified Tokens)

| Run Name | Model | Objective | Actual Tokens Seen | Masked Tokens | Train Time (s) | Val PPL (All / ZH / EN / MX) | Held-Out Test PPL (All / Lex / ZH / EN / MX) | S1 Cloze (`/150`, Sum/PMI) | S1 Rep (`/50`) | S2 Cloze (`/110`, Sum/PMI) | S2 Rep (`/30`) | RepQ `EffRank` (`/20`) | Best Ckpt SHA-256 (prefix) |
|---|---|---|---:|---:|---:|---|---|---|---|---|---|---:|---|
| Step 0 Init | `S2-12M` | Random init | `0` | `0` | `0.0` | `12,645 / 12,750 / 12,743 / —` | — | `83 / —` | `27` | `51 / —` | `22` | `15.47` | — |
| `s2_12m_smoke_20steps` | `S2-12M` | Pure MLM | `15,374` | `2,205` | `39.7` | `3,379 / 7,002 / 1,951 / 3,454` | `3,543 / 3,500 / 7,690 / 1,966 / 3,582` | `69 / 82` | `27` | `58 / 52` | `20` | `15.47` | `bcaad86e...` |
| `s2_12m_smoke_resume_25steps` | `S2-12M` | Resume from step 20 | `+3,635` | `+520` | `28.7` | `3,266 / 7,143 / 1,806 / 3,352` | *(resume verified)* | `67 / 84` | `27` | `57 / 52` | `20` | `15.34` | verified |
| `s2_24m_cpu_pilot_150steps` | `S2-24M` | Pure MLM (`B=4, lr=1e-3`) | `59,722` | `8,596` | `163.6` | `2,002 / 4,418 / 846 / 2,662` | `1,904 / 1,880 / 4,986 / 830 / 2,123` | `75 / 71` | `20` | `58 / 55` | `16` | **`1.02`** (collapsed) | `9d5471d4...` |
| `s2_12m_cpu_pilot_mlm_only` | `S2-12M` | Pure MLM (`B=8, lr=6e-4`) | `316,951` | `45,664` | `337.7` | `1,115 / 2,401 / 511 / 1,394` | `1,054 / 1,044 / 2,569 / 488 / 1,167` | `70 / 70` | `29` | `57 / 63` | `15` | **`2.18`** (anisotropic) | `ef5abb6a...` |
| **`s2_12m_cpu_pilot_mlm_simcse`** | **`S2-12M`** | **MLM + SimCSE (`λ=0.35`, `B=8, lr=6e-4`)** | **`316,951`** | **`45,664`** | **`542.3`** | **`1,042 / 2,222 / 483 / 1,297`** | **`973 / 964 / 2,308 / 462 / 1,071`** | `69 / 71` | `23` | `58 / 57` | **`21`** (`+0.094`) | **`7.23`** (**`3.3×` higher**) | `fac9c876...` |

---

## 4. Key Empirical Findings & Direct Proof of Rule #8

### Finding 1 — Early-MLM Anisotropy Collapse Caught & Mitigated
Our multi-metric representation probe caught classic early-MLM anisotropy collapse live:
- On `S2-24M` (`B=4, lr=1e-3`, pure MLM), validation PPL plunged `6.8×` (`13,696 → 2,002`), **yet `Effective Rank` collapsed from `15.5 → 1.02`** and `Retrieval@1` dropped to `1/15` (`6.7%`).
- On `S2-12M` (`B=8, lr=6e-4`, pure MLM), `Effective Rank` still collapsed to `2.18` (`S2 RepGeo = 15/30 = 50.0%`).
- Adding purely self-supervised **SimCSE dropout contrastive regularization (`λ=0.35`, zero extra labels)** simultaneously:
  1. **Lowered held-out Test PPL across every language** (`1,053.6 → 972.7`, `-7.7%`; ZH `2,569 → 2,308`, EN `488 → 462`, Mixed `1,167 → 1,071`),
  2. **Raised `Effective Rank` by `3.3×`** (`2.18 → 7.23`, preventing rank-1 cone collapse),
  3. **Raised Stage 2 RepGeo accuracy by `+20.0 pp`** (`15/30 → 21/30 = 70.0%`, cosine margin `+0.0026 → +0.0936`) and raised RepQ pairwise margin (`+0.0385 → +0.0854`).

### Finding 2 — Why Perplexity Drop ≠ Converged Language Understanding at `0.32M` Tokens
Despite a **`13.0×` perplexity drop** (`12,645 → 972.7`) and clean learning curves with zero NaNs/explosions, **`316,951` real tokens is only `0.63%` of the `50M` minimum target** (`~25` average exposures and `~3.7` masked predictions per token across `12,288` vocabulary entries). Consequently:
- Cloze accuracy (`~46%–57%`) and full 30-candidate semantic retrieval (`R@1 = 3–5/15`, `LOO-1NN = 1–7/20`) have **NOT yet emerged** beyond early lexical statistics.
- This directly confirms both Rule #8 (lower PPL alone does not prove semantic mastery) and Stage 1's compute audit: unlocking general bilingual Cloze (`>75%–85%`) and cross-lingual semantic retrieval requires executing the packaged **`50M–150M` token GPU run** (`configs/gpu_pretrain_s2_12m_150m.json`, `~0.16–0.51` GPU-hours / `~$0.07–$0.18` on one RTX 4090 / L4 / T4).

### Finding 3 — Checkpoint Resume & Selected Stage 6 Backbone
Live checkpoint resume (`step 20 → step 25`) resumed optimizer state and continued reducing val PPL smoothly (`3,379.23 → 3,266.06`). **`s2_12m_cpu_pilot_mlm_simcse-best.pt`** (`SHA-256: fac9c876fd49b6fb...`, best test PPL `972.71`, highest `EffRank = 7.23`, highest `S2 RepGeo = 21/30`) is selected as the pretrained Stage 2 encoder backbone entering Stage 6–7 E5 integration experiments in the sandbox.

---

## 5. Addendum (2026-11-30): Verified 100% Offline Kaggle 4-vCPU Scaling Run (`13.78M–14.89M` Tokens, `43.5×` Pilot Scale)

Recorded in `artifacts/kaggle_offline_cpu_14m_verified_results.json`. Executed completely offline on Kaggle (`4` CPU cores, `32 GB` RAM, `NO GPU`, `NO Internet`, `PyTorch 2.11.0+cpu`, `--simcse-every 4`, `--max-minutes 420`):

| Run Name | Hardware | Actual Tokens Seen | Throughput | Val PPL (All / ZH / EN / MX) | Held-Out Test PPL (`300`d) | S1 Cloze (`/150`) | S2 Cloze (`/110`, Sum/PMI) | S2 Rep (`/30`) | `LOO-1NN` (`/20`) | `EffRank` (`/20`) |
|---|---|---:|---:|---|---:|---:|---|---:|---:|---:|
| Sandbox Pilot (`s2_12m_cpu_pilot_mlm_simcse`) | 2 vCPU | `316,951` (`0.63%` of 50M) | `~585 tok/s` | `1,042 / 2,222 / 483 / 1,297` | `1,163.90` | `69` | `58 / 57` | `21` | `1/20` | `7.23` |
| **Kaggle Full Pipeline (`s2_12m_kaggle_cpu_full`, step 4332)** | **4 vCPU Offline** | **`13,781,745` (`27.56%` of 50M, `43.5×`)** | **`547 tok/s`** | **`92.11 / 272.45 / 39.38 / 98.24`** | **`123.16`** (**`9.45×` drop!**) | **`80`** | **`55 / 63`** | **`24`** | **`8/20` (`8×`)** | **`10.43`** |
| Kaggle Round 1 Obs. (`s2_12m_kaggle_cpu_40m`, step 4500/4679) | 4 vCPU Offline | `14,887,155` (`29.77%` of 50M) | `591 tok/s` | **`83.17 / 249.97 / 33.70 / 94.15`** | *(pretrain only)* | `80` | **`62 / —`** | **`25`** | `7/20` | **`11.24`** |

**Key Scaling Observations (`0.32M → 13.78M–14.89M` tokens):**
- Held-out `300`-doc test perplexity collapsed **`9.45×`** (`1,163.90 → 123.16`), and English validation perplexity (`33.70–39.38`) already crossed the `< 45` GPU target.
- Self-supervised periodic SimCSE (`--simcse-every 4`) kept representation geometry completely non-collapsed at `43.5×` longer training: **`EffRank = 10.43–11.24`** (exceeding the `> 10.0` GPU target), `LOO-1NN` topic clustering rose **`8×`** (`1/20 → 8/20 = 40%`), and `S2 RepGeo` reached **`24–25/30`**.
- Exported compact inference weights (`s2_12m_kaggle_14m_infer_fp16.pt`, optimizer stripped) weigh **`33.3 MB`**.
- **Honest Scale Status (`G7 = PARTIAL_KAGGLE_SCALE`):** At `27.56%` of the `50M` token minimum target, Chinese PPL (`249.97–272.45`) and Cloze (`55–62/110`) are still actively improving — full `50M–150M` GPU pretraining remains required for final language promotion.
