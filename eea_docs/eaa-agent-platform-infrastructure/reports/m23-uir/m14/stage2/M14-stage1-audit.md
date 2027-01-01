# M14 Stage 2 — Stage 0: Stage 1 Audit & Frozen Baseline Verification

**Audited At (UTC):** `2026-11-29T16:03:11Z`  
**Active Working Branch:** `arena/1b8a78a0-eea` (branched from merged `main` commit `85669654284557c6f6a754b457abaf7dde1bcce5`, PR #10 merge of Stage 1 `arena/45f74588-eea`)  
**Machine-Readable Audit Artifact:** `training/nla/m23-uir/m14/stage2/artifacts/stage0_audit.json`  
**Audit Script:** `training/nla/m23-uir/m14/stage2/stage0_audit.py`

---

## 1. Executive Summary

Stage 0 completed a full forensic audit of the Stage 1 foundation pilot, Git state, frozen benchmark manifests, `E4_PartialFreeze` 3-seed artifacts, and practical-diagnostic provenance before writing any Stage 2 architecture or training code.

Key verified conclusions:
1. **Git State Verified:** Active branch is `arena/1b8a78a0-eea` at commit `8566965` (`Merge pull request #10 from tryoooooofff/arena/45f74588-eea`). All frozen Stage 1 reports, scripts, benchmarks, and JSON artifacts are intact and untouched.
2. **Exact Resolution of the `160` vs `150 + 50` Benchmark-Count Discrepancy:** There is **zero corruption or missing items** in `m14_lang_gen_benchmark_v1.json`. It contains **160 unique records** partitioned cleanly by inclusion–exclusion: `110` cloze-only records + `40` dual-probe records (`A01–A20` and `B01–B20`, each carrying both cloze and representation-geometry triplet fields) + `10` representation-only records (`F01–F10`). Thus Cloze denominator = `110 + 40 = 150`, Representation Geometry denominator = `40 + 10 = 50`, and `150 + 50 − 40 = 160`. The frozen benchmark file was **NOT modified**; SHA-256 matches the freeze manifest bit-for-bit.
3. **Frozen Tracked Files Verified; Gitignored `.pt` Binaries Explicitly Accounted For:** Every tracked frozen file (`E5_CorefCombined-tokenizer.json`, `E5_CorefCombined-seed43-meta.json`, `phase5_independent_symbol_rel_test.json`, `E8_M13BiAttnFlash-tokenizer.json`, `m14_lang_gen_benchmark_v1.json`, `m14_acceptance_suite_v1.json`) matches its recorded Stage 1 SHA-256 with `100%` bit-level identity. Because `.gitignore` excludes binary `.pt` checkpoints (`m13/checkpoints/*.pt`, `m13_rel/checkpoints/*.pt`, `m14/checkpoints/*.pt`), those `.pt` binaries are absent in a fresh checkout of `main` and are **explicitly logged as `GITIGNORED_NOT_IN_FRESH_CHECKOUT`**, never fabricated. For Stage 6–8 integration, `E5_CorefCombined` is deterministically reproduced via unmodified `m13_rel` training code into an **isolated Stage 2 directory** (`training/nla/m23-uir/m14/stage2/reproduced_e5/`) without ever writing to or modifying `m13/` or `m13_rel/`.
4. **Separate Practical Diagnostics Strictly Preserved:** The 8-prompt recovered Studio practical diagnostic (`5/8 = 62.5%` on E5) and the user's separately reported 10-question practical test (`1.5/10 → 4.5/10`) are kept strictly separate. The 2 earliest prompts rolled off Studio's ephemeral 8-run preview ring buffer and are never fabricated.

---

## 2. Exact Git Branch & Commit Provenance

| Property | Verified Value |
|---|---|
| Active branch | `arena/1b8a78a0-eea` |
| `HEAD` commit (full) | `85669654284557c6f6a754b457abaf7dde1bcce5` |
| `HEAD` commit (short) | `8566965` (`Merge pull request #10 from tryoooooofff/arena/45f74588-eea`) |
| Clone depth | Shallow checkout of merged `main` (`--is-shallow-repository = true`) |
| Stage 1 reports present | Yes (`reports/m23-uir/m14/M14-foundation-pilot-report.md` and all 5 companion reports) |
| Stage 1 frozen directory modified? | **No** (`m13/`, `m13_rel/`, `scripts/`, and Stage 1 `m14/` files remain untouched) |

---

## 3. Forensic Resolution of the `160` vs `150 + 50` Benchmark-Count Discrepancy

### 3.1 `m14_lang_gen_benchmark_v1.json` (Frozen — Unmodified)
- **File:** `training/nla/m23-uir/m14/benchmarks/m14_lang_gen_benchmark_v1.json`
- **Manifest SHA-256:** `8171853260496894e3cd4d2c5b1b23c43a36f6d7f9a016c70145910c8a033b4c`
- **Live SHA-256:** `8171853260496894e3cd4d2c5b1b23c43a36f6d7f9a016c70145910c8a033b4c` (**MATCH**)
- **Unique JSON Records:** `160` (`160` distinct IDs `A01–H20`, `0` duplicates, `0` empty records)

| Category | Total Records | Cloze-Only | Dual (Cloze + RepGeo) | RepGeo-Only | Cloze Probes | RepGeo Probes |
|---|---:|---:|---:|---:|---:|---:|
| `A_lexical` | 20 | 0 | 20 (`A01–A20`) | 0 | 20 | 20 |
| `B_contextual_polysemy` | 20 | 0 | 20 (`B01–B20`) | 0 | 20 | 20 |
| `C_syntax_grammar` | 20 | 20 | 0 | 0 | 20 | 0 |
| `D_semantic_relations` | 20 | 20 | 0 | 0 | 20 | 0 |
| `E_compositional_gen` | 20 | 20 | 0 | 0 | 20 | 0 |
| `F_bilingual_alignment` | 20 | 10 (`F11–F20`) | 0 | 10 (`F01–F10`) | 10 | 10 |
| `G_symbol_numeric_unit` | 20 | 20 | 0 | 0 | 20 | 0 |
| `H_long_context_discourse` | 20 | 20 | 0 | 0 | 20 | 0 |
| **Total** | **160** | **110** | **40** | **10** | **150** | **50** |

**Exact Inclusion–Exclusion Proof:**
$$\text{Total Unique Items} = 110_{\text{cloze-only}} + 40_{\text{dual}} + 10_{\text{rep-only}} = 160$$
$$\text{Cloze Probes} + \text{RepGeo Probes} - \text{Dual Overlap} = 150 + 50 - 40 = 160$$

Stage 1's `m14_lang_eval.py` correctly iterates over every item with `template/good/bad` (`150` probes) for Cloze accuracy and every item with `rep_triplet` (`50` probes) for Representation Geometry accuracy. In Stage 2 reporting, both denominators (`150` Cloze probes and `50` RepGeo probes over `160` unique records with `40` dual-probe overlap in `A` and `B`) are always stated explicitly so there is zero ambiguity.

### 3.2 `m14_acceptance_suite_v1.json` (Frozen — Unmodified)
- **File:** `training/nla/m23-uir/m14/benchmarks/m14_acceptance_suite_v1.json`
- **Manifest SHA-256:** `bed6ea6c4da39d1a9b1b9f33639ea6410e77904c98ab7a41de23c5a16cd507fd`
- **Live SHA-256:** `bed6ea6c4da39d1a9b1b9f33639ea6410e77904c98ab7a41de23c5a16cd507fd` (**MATCH**)
- **Composition:** `48` unique items = `24` `language_cloze` + `24` E2E structured items (`16` `e5_task` + `4` `e5_paraphrase_pair` + `4` `e5_abstention`).

---

## 4. Frozen File SHA-256 Immutability Audit

| Artifact Key | Path | Status on Fresh Checkout | Expected Stage 1 SHA-256 | Live SHA-256 |
|---|---|---|---|---|
| `e5_tokenizer` | `m13_rel/checkpoints/E5_CorefCombined-tokenizer.json` | **MATCH** | `bae4e5c9...6ac0727` | `bae4e5c9...6ac0727` |
| `e5_meta` | `m13_rel/checkpoints/E5_CorefCombined-seed43-meta.json` | **MATCH** | `32f61947...601d8761` | `32f61947...601d8761` |
| `phase5_frozen_test` | `m13_rel/data/phase5_independent_symbol_rel_test.json` | **MATCH** | `fc762030...1b31e9e` | `fc762030...1b31e9e` |
| `e0_frozen_m13_tokenizer` | `m13/checkpoints/E8_M13BiAttnFlash-tokenizer.json` | **MATCH** | `ef1f94f2...24d3a5dc` | `ef1f94f2...24d3a5dc` |
| `e5_checkpoint` | `m13_rel/checkpoints/E5_CorefCombined-seed43.pt` | `GITIGNORED_NOT_IN_FRESH_CHECKOUT` | `19d13508...f729f7` | *(not tracked in Git)* |
| `e0_frozen_m13_checkpoint` | `m13/checkpoints/E8_M13BiAttnFlash-seed43.pt` | `GITIGNORED_NOT_IN_FRESH_CHECKOUT` | `13f63f46...ce99ad7` | *(not tracked in Git)* |

**Transparency note on `.pt` binaries (Updated Policy):** `.gitignore` keeps binary `.pt` checkpoints (`m13/checkpoints/*.pt`, `m13_rel/checkpoints/*.pt`, `m14/checkpoints/*.pt`, `m14/stage2/checkpoints/*.pt`) out of Git diffs to avoid repository bloat, **and all canonical `.pt` model weights are now explicitly authorized and published as GitHub Release assets** (auto-fetched into local `checkpoints/` / `reproduced_e5/` via `training/nla/m23-uir/ensure_release_weights.py`), while also remaining deterministically reproducible from committed training scripts.

---

## 5. Verified Stage 1 `E4_PartialFreeze` 3-Seed Configuration & Results

All three Stage 1 seeds (`17`, `29`, `43`) ran identical verified hyperparameters:
- `epochs = 4`, `batch_size = 16`, `lr_backbone = 4e-4`, `lr_head = 2.5e-3`, `lr_task = 2e-4`, `warmup_steps = 80`, `head_warmup_steps = 120`, `replay_every = 2`, `replay_batch_size = 16`, `replay_weight = 1.5`, `l2_anchor = 2e-4`, `weight_decay = 0.0`, `untied_head = True`, `max_replay_episodes = 4800`, `trainable_params = 779,085`.

| Seed | Best Ckpt SHA-256 (prefix) | Train Time (s) | MLM Tokens Seen | Heldout PPL (all / lex) | Cloze Sum / PMI (`/150`) | RepGeo (`/50`) | Acc v1 (`/48`) | P5 E2E (`/60`) | CorefSwap (`/10`) | Drift (`emb` / `sa` / `gru+coref+rel`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| `17` | `562ba71d...` | 686.6 | 3,689,960 | `163.67 / 216.37` | `83 / 77` | `35` | `34` | `52` | `10` | `4.41 / 6.93 / 0.00` |
| `29` | `d414eccf...` | 663.2 | 3,689,960 | `164.43 / 220.66` | `80 / 82` | `33` | `36` | `52` | `10` | `4.33 / 6.89 / 0.00` |
| `43` | `0a1bce69...` | 692.4 | 3,689,960 | `164.18 / 220.00` | `82 / 78` | `32` | `37` | `52` | `10` | `4.37 / 6.84 / 0.00` |
| **Mean** | — | **680.7** | **3,689,960** | **`164.09 / 219.01`** | **`81.7 / 79.0`** | **`33.3`** | **`35.7`** | **`52.0`** | **`10.0`** | **`4.37 / 6.89 / 0.00`** |

**Confirmed Stage 1 Architectural Ceilings Driving Stage 2:**
1. **Tokenizer bottleneck:** Legacy `T5` vocabulary (`1,470` tokens) triggered `56.45%` UTF-8 byte fallback on natural bilingual text — starving subword lexical representations.
2. **Encoder capacity bottleneck:** Only `~0.78M` trainable encoder parameters (`d_model=80`, 1-layer BiGRU + 1-layer self-attention, `lang_dim=192`) caused `Cloze` accuracy to plateau near `~54.4%` (`81.7/150`) and `RepGeo` near `66.7%` (`33.3/50`).
3. **Corpus scale bottleneck:** `~0.92M` unique training tokens (`3.69M` token passes over 4 epochs) is ~50×–150× below general bilingual language modeling scale.

---

## 6. Strict Separation of Historical Practical Diagnostics

| Diagnostic Suite | Denominator | Provenance | E5 Baseline | Policy in Stage 2 |
|---|---:|---|---|---|
| **Recovered Studio Practical Diagnostic** | `8` (`recovered_user_practical_runs.json`) | Last 8 runs retained in Studio's ephemeral preview ring buffer | `5/8` (`62.5%`, `8/8` offline=Studio parity) | Reported ONLY in its own separate diagnostic section; never mixed with frozen acceptance benchmarks |
| **User's Full Practical Test** | `10` (user-reported externally) | User's 10 manual Studio prompts (`1.5/10` on prior M13 → `4.5/10` on E5); earliest 2 prompts rolled off ring buffer | `4.5/10` (user-reported) | Referenced strictly as a separate historical user observation; the 2 rolled-off prompts are NEVER reconstructed or fabricated |
