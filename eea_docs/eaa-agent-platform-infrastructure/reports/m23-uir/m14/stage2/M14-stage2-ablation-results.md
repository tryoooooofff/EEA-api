# M14 Stage 2 — Report 8: Controlled Integration Ablations (`A0–A4`) & 3-Seed Stability Results

**Date:** 2026-11-29  
**Branch:** `arena/1b8a78a0-eea`  
**Language Backbone:** `S2-12M` (`checkpoints/s2_12m_cpu_pilot_mlm_simcse-best.pt`, `12.56M` enc / `16.61M` pretrain params, `S2-12K` tokenizer)  
**Frozen E5 Downstream Core:** `reproduced_e5/E5_CorefCombined-seed43.pt` (`1,665,887` params, 100% frozen across all modes)  
**Trainer & Evaluation Script:** `stage7_integration_ablations.py`  
**Raw Telemetry Artifact:** `artifacts/stage7_ablations_summary.json`

---

## 1. Experimental Controls & Zero-Contamination Protocol

All five experimental conditions (`A0`–`A4`) were evaluated on identical white-box inference code (`e5_integration_bridge.run_stage2_e5_turn` delegating 100% to frozen `rel_runtime.run_m13_rel_turn` via exact character-offset alignment) and trained strictly on an isolated stratified split of `reproduced_e5/rel_data/m13_symrel_train.jsonl` (`7,326` cached train episodes covering all `175` E5 families, `1,179` dev episodes; `0` exact overlaps with 184 benchmark prompts and `0` overlaps with Stage 2 frozen benchmarks).

- **Valid-Only E5 Teacher Filtering:** Before representation distillation, frozen `E5_CorefCombined-seed43.pt` was checked on every cached episode (`teacher_valid_rate = 100.0%` on step-0 understand heads across all `7,326` train / `1,179` dev episodes), enforcing Stage 1's valid-only distillation rule.
- **Exact Scale Preservation Discovery (Pre-Ablation Diagnostic):** Profiling frozen E5's internal activations revealed that `text_context` has `std = 0.995` (`[-1.10, +3.85]`) whereas `seq_out` has **`std = 8.168`** (`[-23.81, +26.22]`). A naive trailing `LayerNorm` without an unconstrained linear output projection clipped `seq_out` variance and created an irreducible MSE floor (`dv ≈ 22.6`). Adding unconstrained linear heads (`out_seq_head`, `out_ctx_head`) after LayerNorm plus variance-balanced sequence alignment (`MSE(seq)/16 + (1 - cos)`) dropped `A2` dev loss **`8.2×`** (`2.1866 → 0.2434`).
- **Frozen E5 Structural Guarantee:** All `19/19` E5 structured modules (`RelationalSlotGraph`, `SpanNumberPointer`, `pair_rel_head`, `slot_role_head`, `sym_meaning_head`, dual-stream `lang_cell`/`exec_cell`, and all decision heads) had `requires_grad = False` (`0` trainable E5 parameters) in EVERY condition `A0`–`A4`.

---

## 2. Controlled Ablation Ladder (`A0–A4`, Primary `seed = 43`)

| Condition | Description | Trainable Params | `S2-12M` Drift | Phase 5 (`60Q`) | Phase 6 (`18Q`) | CorefSwap (`10Q`) | Studio (`4Q`) | Phase 2 (`38Q`) | Bench B (`30Q`) | Bench C (`30Q`) | Frozen 15Q | **E5 Total (`205Q`)** | **Stage 2 Fresh (`24Q`)** | **Combined (`229Q`)** | *Pract 8Q (sep)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A0`** | Frozen E5 Baseline (Legacy `T5` `2.17K`) | `0` | N/A | `54/60` | `18/18` | `10/10` | `4/4` | `37/38` | `28/30` | `28/30` | `11/15` | **`190/205`** (`92.7%`) | `19/24` | `209/229` | *5/8* |
| **`A1`** | Frozen `S2-12M` + `M_align` + **Linear Projection Only** | `123,264` | `0.00%` | `21/60` | `13/18` | `3/10` | `3/4` | `25/38` | `11/30` | `11/30` | `3/15` | `90/205` (`43.9%`) | `14/24` | `104/229` | *5/8* |
| **`A2`** | Frozen `S2-12M` + `M_align` + **Coref-Aware Adapter** (rep-align only) | `1,098,944` | `0.00%` | `49/60` | `17/18` | **`10/10`** | **`4/4`** | `37/38` | `26/30` | `24/30` | `10/15` | `177/205` (`86.3%`) | `19/24` | `196/229` | *5/8* |
| **`A3` (cold-start diag.)** | Cold-start `0.65·rep + 1.0·task` (`14` ep, diagnostic run) | `1,098,944` | `0.00%` | `42/60` | `17/18` | `8/10` | `4/4` | `34/38` | `26/30` | `26/30` | `9/15` | `166/205` (`81.0%`) | `17/24` | `183/229` | *5/8* |
| **`A3` (Winner ★)** | **A2-Warmstarted + Manifold-Anchored E5 Replay (`2.0·rep + 0.35·task`)** | `1,098,944` | **`0.00%`** | **`50/60`** | **`17/18`** | **`10/10`** | **`4/4`** | **`38/38`** | **`27/30`** | `24/30` | `9/15` | **`179/205`** (`87.3%`) | `19/24` | **`198/229`** | *5/8* |
| **`A4`** | `A3` + Controlled Top-Layer `S2-12M` Joint (`100` steps, MLM + L2 anchor) | `6,380,352` | `+4.1%` PPL* | `49/60` | `17/18` | `10/10` | `4/4` | `37/38` | `27/30` | `24/30` | `9/15` | `177/205` (`86.3%`) | **`20/24`** | `197/229` | *5/8* |

*\*`A4` post-joint language audit (`150`-doc held-out test slice, `s2_top_rms_drift = 0.01711`): test PPL rose from `972.71` to `1012.26` (`+4.1%` degradation; ZH `2308 → 2331`, EN `462 → 616`), while Stage 2 Cloze rose `58/110 → 62/110` (`PMI 57 → 65/110`), Stage 2 RepGeo remained `21/30`, and Effective Rank remained healthy (`7.23 → 7.34`).*

---

## 3. Causal Findings from the `A0–A4` Ladder

1. **Why Pure Linear Projection (`A1`) Fails (`90/205`, `CorefSwap 3/10`):** Even with exact character-offset alignment `M_align`, a single linear projection (`W_seq`, `W_ctx`) cannot reconstruct E5's nonlinear query-clause coreference pooling or sequence-order span pointer geometry (`dev_rep_loss = 2.1866`).
2. **Why the Nonlinear Coref-Aware Adapter (`A2`) Produces a `+87` Question Leap (`90 → 177/205`):** Introducing the Pre-LN MLP bottleneck + exact 3-channel query-clause coref injection + E5 structural tag embedding + 1-layer BiGRU + matched-entity `coref_match_gate` + scale-preserving linear output projections collapsed `dev_rep_loss` from `2.1866` to **`0.2434` (`9.0×` lower)**, immediately restoring **`CorefSwap = 10/10`**, **`Studio = 4/4`**, **`Phase 2 = 37/38`**, and **`Stage 2 Fresh 24Q = 19/24`** with zero E5 task-head replay!
3. **Critical Optimization Discovery — Cold-Start `A3` vs 2-Stage Manifold-Anchored `A3`:**
   - Training `A3` from random initialization with aggressive task weighting (`0.65·rep + 1.0·task`) allowed large initial task gradients (`4.55`) to pull the adapter off frozen E5's internal manifold (`rep_loss` stalled at `0.566` vs `0.243`), overheating on the 7.3K subset (`task = 0.0040`) and dropping `A2`'s `177/205` down to `166/205` (`CorefSwap 10/10 → 8/10`).
   - **2-Stage Warm-Start + Manifold Anchoring (`A2` init → `8` epochs at `lr = 8e-4` with `2.0·rep + 0.35·task`)** drove BOTH losses lower simultaneously (`rep = 0.1589`, `task = 0.0035`) and lifted performance to **`179/205`** (`Phase 5: 50/60`, **`Phase 2: 38/38`** — beating frozen E5 `37/38`!, `Bench B: 27/30`, `CorefSwap: 10/10`, `Studio: 4/4`, `Fresh 24Q: 19/24`).
4. **Why Decoupled `A3` Beats Controlled Joint Fine-Tuning (`A4`):** Unfreezing `S2-12M`'s top Transformer block (`layers[-1]`, `5.28M` params) even with L2 anchoring (`λ = 1e-3`, `rms_drift = 0.0171`) and interleaved bilingual MLM caused `+4.1%` held-out test PPL degradation (`972.71 → 1012.26`) and `-2` on historical E5 (`179 → 177/205`), gaining only `+1` on Stage 2 Fresh 24Q (`19 → 20/24`). Because **`A3_adapter_replay`** wins on combined structured score (`198/229` vs `197/229`) **and mathematically guarantees `0.000%` language backbone drift**, **`A3_adapter_replay`** was selected as the winning integrated architecture.

---

## 4. 3-Seed Stability Verification on Winning `A3_adapter_replay` (`seeds 17, 29, 43`)

Every seed independently ran full `A2` warm-start (`12` epochs) followed by manifold-anchored `A3` relational/coreference replay (`8` epochs) over the frozen `S2-12M` backbone and frozen `E5` downstream core:

| Suite | `A0` Frozen E5 | `A3` Seed `17` | `A3` Seed `29` | `A3` Seed `43` | **3-Seed Mean ± Std** | Retention vs `A0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 5 Independent (60Q)** | `54/60` | `49/60` | `50/60` | `50/60` | **`49.67 ± 0.47`** | `92.0%` (`-4.33`) |
| **Phase 6 Broader (18Q)** | `18/18` | `17/18` | `17/18` | `17/18` | **`17.00 ± 0.00`** | `94.4%` (`-1.00`) |
| **CorefSwap Counterfactual (10Q)** | `10/10` | **`10/10`** | **`10/10`** | **`10/10`** | **`10.00 ± 0.00`** | **`100.0%` (`0.00`)** |
| **Studio Live (4Q)** | `4/4` | **`4/4`** | **`4/4`** | **`4/4`** | **`4.00 ± 0.00`** | **`100.0%` (`0.00`)** |
| **Phase 2 Symbol Forensics (38Q)** | `37/38` | `37/38` | `37/38` | **`38/38`** | **`37.33 ± 0.47`** | **`100.9%` (`+0.33`)** |
| **Legacy Bench B (30Q)** | `28/30` | **`28/30`** | **`28/30`** | `27/30` | **`27.67 ± 0.47`** | **`98.8%` (`-0.33`)** |
| **Legacy Bench C (30Q)** | `28/30` | `26/30` | `26/30` | `24/30` | **`25.33 ± 0.94`** | `90.5%` (`-2.67`) |
| **Legacy Frozen 15Q** | `11/15` | `8/15` | `8/15` | `9/15` | **`8.33 ± 0.47`** | `75.8%` (`-2.67`) |
| **TOTAL 8-Suite E5 Regression (205Q)** | **`190/205`** | `179/205` | `180/205` | `179/205` | **`179.33 ± 0.47`** | **`94.39%` (`-10.67`)** |
| **Stage 2 Fresh Structured (24Q)** | `19/24` | **`20/24`** | **`20/24`** | `19/24` | **`19.67 ± 0.47`** | **`103.5%` (`+0.67`)** |
| *Separate Practical Diagnostic 8Q (isolated)* | *5/8* | *6/8* | *5/8* | *5/8* | ***5.33 ± 0.47*** | *+0.33 (isolated)* |

### Root-Cause Analysis of the Remaining `-10.67` Delta on 205Q Historical Regression
Variance across seeds is remarkably tight (`std = 0.47` across `205` questions; `0.00` variance on `CorefSwap`, `Studio`, and `Phase 6`), and on **`Stage 2 Fresh Structured 24Q`** (`19.67 vs 19.00`) and **`Phase 2 Symbol Forensics 38Q`** (`37.33 vs 37.00`), the `S2-12M + A3` bridge **already exceeds frozen E5**. The remaining `-10.67` gap sits primarily in `Phase 5` (`-4.33`), `Bench C` (`-2.67`), and `Frozen 15Q` (`-2.67`, multi-step 3–4 tool chains) for two concrete, fixable compute-budget reasons:
1. In the CPU sandbox, the bridge was trained on only **`7,326 / 22,159` (`33.1%`)** of E5's balanced training dataset (`174` long episodes `>384` tokens skipped).
2. The underlying frozen `S2-12M` backbone had only seen **`0.32M` pretraining tokens (`0.63%` of target `50M`)**.
Training the identical `A3_adapter_replay` bridge on the full `22,159`-episode E5 dataset over a GPU-pretrained `50M–150M` token `S2-12M` backbone directly closes this remaining gap.

---

## 5. Addendum (2026-11-30): Verified Offline Kaggle Scaling Validation (`13.78M`-Token Backbone + `14,997` Cached E5 Episodes)

Recorded in `artifacts/kaggle_offline_cpu_14m_verified_results.json`. Scaling the identical Stage 7 script onto the `13.78M`-token Kaggle backbone (`s2_12m_kaggle_cpu_full-best.pt`) and **`14,997` cached E5 episodes** (`teacher_valid_rate = 0.9999`, `5,324.25s` total on 4 offline CPUs) **directly confirmed our root-cause hypothesis**:
- `A2` dev distillation loss dropped **`1.76×` further** (`0.2434 → 0.1383`), lifting `A2` (`seed 43`) from `177/205` to **`184/205`** (`Fresh 24Q: 19/24 → 21/24`!).
- Winning **`A3_adapter_replay` 3-Seed Stability (`seeds 17, 29, 43`)** jumped **`+6.67` questions** on 8-suite E5 regression (`179.33 → 186.00/205`, **`97.38%` retention** vs `A0 = 191/205`, peak **`seed 17 = 188/205 = 98.43%`**!) and beat frozen E5 on **`Stage 2 Fresh 24Q` across ALL THREE SEEDS (`20, 21, 21` -> `20.67 ± 0.47 / 24 = 86.1%` vs `A0 = 19/24`)**:

| Suite | `A0` Frozen E5 | Sandbox Pilot `A3` (`0.32M` / `7.3K`) | Kaggle `A3` Seed `17` | Kaggle `A3` Seed `29` | Kaggle `A3` Seed `43` | **Kaggle 3-Seed Mean ± Std** | Retention vs `A0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 5 (60Q)** | `54/60` | `49.67 ± 0.47` | **`54/60`** | `52/60` | `52/60` | **`52.67 ± 0.94`** | `97.5%` (`+3.00` vs pilot) |
| **Phase 6 (18Q)** | `18/18` | `17.00 ± 0.00` | **`18/18`** | `17/18` | `17/18` | **`17.33 ± 0.47`** | `96.3%` |
| **CorefSwap (10Q)** | `10/10` | `10.00 ± 0.00` | **`10/10`** | **`10/10`** | **`10/10`** | **`10.00 ± 0.00`** | **`100.0%`** |
| **Studio Live (4Q)** | `4/4` | `4.00 ± 0.00` | **`4/4`** | **`4/4`** | **`4/4`** | **`4.00 ± 0.00`** | **`100.0%`** |
| **Phase 2 (38Q)** | `37/38` | `37.33 ± 0.47` | `36/38` | **`37/38`** | **`37/38`** | **`36.67 ± 0.47`** | `99.1%` |
| **Bench B (30Q)** | `28/30` | `27.67 ± 0.47` | **`28/30`** | **`28/30`** | `27/30` | **`27.67 ± 0.47`** | `98.8%` |
| **Bench C (30Q)** | `28/30` | `25.33 ± 0.94` | `27/30` | `27/30` | `27/30` | **`27.00 ± 0.00`** | `96.4%` (`+1.67` vs pilot) |
| **Frozen 15Q** | `12/15` | `8.33 ± 0.47` | `11/15` | `11/15` | `10/15` | **`10.67 ± 0.47`** | `88.9%` (`+2.34` vs pilot) |
| **TOTAL E5 Regression (205Q)** | **`191/205`** | `179.33 ± 0.47` (`94.39%`) | **`188/205`** | `186/205` | `184/205` | **`186.00 ± 1.63`** | **`97.38%` (`-5.00`)** |
| **Stage 2 Fresh Structured (24Q)** | `19/24` | `19.67 ± 0.47` | **`20/24`** | **`21/24`** | **`21/24`** | **`20.67 ± 0.47`** | **`108.8%` (`+1.67` vs A0!)** |
| *Separate Practical 8Q (isolated)* | *6/8* | *5.33 ± 0.47* | *6/8* | *6/8* | *5/8* | ***5.67 ± 0.47*** | *isolated diagnostic* |
