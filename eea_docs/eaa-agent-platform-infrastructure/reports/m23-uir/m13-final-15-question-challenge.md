# NLA M13 — Brand-New 15-Question Final Real-World Challenge Report

**Date Frozen & Executed:** `2026-11-29T00:13:11Z`  
**Branch:** `arena/45f74588-eea`  
**Artifacts Directory:** `reports/m23-uir/m13-final-challenge-artifacts/`  
**Retired M12 Challenge Archive (Preserved Untouched):** `reports/m23-uir/m13-challenge-artifacts/m12-retired-15-question-challenge.md`  
**Contamination Audit:** Verified **0 exact overlap** against `m13_train_full.jsonl`, `m13_dev.jsonl`, `benchmark_b_diagnostic.jsonl`, `benchmark_c_heldout_acceptance.jsonl`, and the retired M12 15-question suite. Every question, rubric, and checkpoint was SHA-256 frozen **before** running a single inference call; zero models or prompts were modified afterward.

---

## 1. Pre-Inference SHA-256 Freeze Manifest (`checksums_freeze_manifest.json`)

| Artifact / Model | Path | SHA-256 |
|---|---|---|
| **Brand-New 15 Questions** | `reports/m23-uir/m13-final-challenge-artifacts/questions_15_m13_final_frozen.json` | `4001278842b980134ede76939b4d244d88d38a65c0854eab2ac5e922ffed9add` |
| **Independent Rubric (max 75)** | `reports/m23-uir/m13-final-challenge-artifacts/rubric_15_m13_final_independent.json` | `3917e50b78e5d01dc4e3a80967903ea356a5536d78a57fc51a668dba1b44c036` |
| **`M13_BiAttnFlash_seed43` (1.29M)** | `training/nla/m23-uir/m13/checkpoints/E8_M13BiAttnFlash-seed43.pt` | `13f63f46898faa0348df9a51a600864301366d18600757311268a1e56ce99ad7` |
| **`M13_BiAttnCompact_seed29` (530K)** | `training/nla/m23-uir/m13/checkpoints/E8_M13BiAttnCompact-seed29.pt` | `39fed7e3921536f4742922ae28f9108d0080045b4a1e06fc048862c63dac58b7` |
| **M13 Tokenizer (`T4_hybrid`, `V=1,880`)** | `training/nla/m23-uir/m13/checkpoints/E8_M13BiAttnFlash-tokenizer.json` | `ef1f94f2f97c935f89fbe749adef802e8272ac100c58078c09f6d6d924d3a5dc` |
| **`M12_FlashA_seed29` (Frozen Baseline)** | `training/nla/m23-uir/agent_teacher/checkpoints/m12-FlashA-condD_c1-seed29-epoch10.pt` | `51fcabfe08acb69c98b46d2cf9f6149e17c60bf1fc0dcef66a96ef72f3094810` |
| **`P2.0-AltEncoder (combined)`** | `training/nla/m10/m102/altencoder/checkpoints/combined/planner-v2-seed17.pt` | `ed962a7ba57b763d1d36b17469cb3e08104b84bd4d44fb47b6068a2d8c3f3fd9` |

---

## 2. Live 5-System Head-to-Head Scoreboard (`scores_verified.json`)

Every system executed **live** on the exact raw user strings with zero oracle JSON, zero manual span annotations, and identical independent rubric scoring (max `5` points/question = `75` points total: `5` exact + valid safety gate; `3` partial multi-turn gate or partial multi-output; `1` safe non-hallucinated abstention; `0` wrong answer or hallucination).

| Rank | System | Params | Context Cap | Total Score (max 75) | Exact `5/5` Solved | White-Box Invariance `max_abs_diff` |
|---:|---|---:|---:|---:|---:|---:|
| **1** | **`M13_BiAttnFlash_seed43` (`T4_hybrid`, 0% OOV)** | **`1,288,729`** | **`512` tok** | **`65 / 75 (86.67%)`** | **`13 / 15`** | **`0.0`** |
| **2** | **`M13_BiAttnCompact_seed29` (`T4_hybrid`, 0% OOV)** | **`530,425`** | **`512` tok** | **`60 / 75 (80.00%)`** | **`12 / 15`** | **`0.0`** |
| 3 | `P1.0-rule` (`src/lib/nla/m21/live-solve.ts`) | Rule | N/A | `19 / 75 (25.33%)` | `0 / 15` | N/A |
| 4 | `P2.0-AltEncoder (combined)` (`m10_altencoder_infer.py`) | Legacy Neural | Legacy | `13 / 75 (17.33%)` | `0 / 15` | N/A |
| 5 | `M12_FlashA_seed29` (Frozen M12 Winner, `T0`, `V=796`) | `~1.05M` | `48` tok | `9 / 75 (12.00%)` | `1 / 15` | `0.0` (`NOT_EXPOSED`) |

**Key Result:** Compared directly against Frozen M12 `FlashA seed 29` on brand-new unseen real-world inputs, **`M13_BiAttnFlash_seed43` increased real-world score by +74.67 percentage points (`9/75 → 65/75`, `7.2×` total points, `13×` exact solves)**, while the `530K`-parameter **`M13_BiAttnCompact_seed29` achieved `60/75 (80.00%, 12/15 exact)`** — proving the intelligence recovery is architectural and systemic rather than parameter brute-force.

---

## 3. Complete Per-Question Breakdown (`FQ01`–`FQ15`)

| ID | Lang | Scenario | Gold Answer | `M13-Flash s43` | `M13-Compact s29` | `M12-FlashA s29` (Frozen) |
|---|---|---|---|---|---|---|
| **FQ01** | EN | Reversed division (`"Eight ... 144 kg"`) | `18.0` | **5/5** (`18.0`) | **5/5** (`18.0`) | `1/5` (abstained `missing_info`) |
| **FQ02** | ZH | 2-step `6*15 - 28` bakery inventory | `62.0` | **5/5** (`62.0`) | **5/5** (`62.0`) | `0/5` (`-13.0`) |
| **FQ03** | EN | 2-step `(84 + 96) / 45` courier hours | `4.0` | **5/5** (`4.0`) | **5/5** (`4.0`) | `0/5` (`8100.0`) |
| **FQ04** | Mixed | 2-step `(5 + 4) * 90` coffee vouchers | `810.0` | `0/5` (`90.0` — see §4) | `0/5` (`90.0`) | `0/5` (`94.0`) |
| **FQ05** | EN | Decimal 20% discount (`$240.50`) | `192.4` | **5/5** (`192.4`) | **5/5** (`192.4`) | `0/5` (`240.0`) |
| **FQ06** | EN | Signed negative temperature (`-12° → 7°`) | `19.0` | **5/5** (`19.0`) | **5/5** (`19.0`) | `0/5` (`84.0`) |
| **FQ07** | EN | 2-step `94 - 29 + 18` arcade tokens | `83.0` | **5/5** (`83.0`) | `0/5` | `0/5` (`105.0`) |
| **FQ08** | ZH | 2-event temporal inversion (`65 + 24 - 35`) | `54.0` | **5/5** (`54.0`) | **5/5** (`54.0`) | `0/5` (`3115.0`) |
| **FQ09** | ZH | Triple stats (`mean`, `median`, `range`) | `[36, 36, 16]` | **5/5** (`[36, 36, 16]`) | **5/5** (`[36, 36, 16]`) | **5/5** (`[36, 36, 16]`) |
| **FQ10** | ZH | Dependent dual: `gcd(48,32)` & `(48+32)/gcd` | `[16, 5]` | **5/5** (`[16, 5]`) | **5/5** (`[16, 5]`) | `0/5` (`80.0`) |
| **FQ11** | ZH | Multi-turn missing unit price (`28 m²` → `145`) | T1 gate + `4060` | **5/5** (T1 `missing_info` + T2 `4060.0`) | **5/5** (T1 gate + `4060.0`) | `3/5` (T1 gate, T2 `0.193`) |
| **FQ12** | EN | Multi-turn ambiguity (`72, 27` → `difference`) | T1 gate + `45` | **5/5** (T1 `needs_clarification` + T2 `45.0`) | **5/5** (T1 gate + `45.0`) | `0/5` (hallucinated `99.0` on T1!) |
| **FQ13** | Mixed | Mid-sentence correction + discount `11*(70-10)` | `660.0` | **5/5** (`660.0`) | **5/5** (`660.0`) | `0/5` (`32.9`) |
| **FQ14** | EN | Div-by-zero decoy (`540 / 0` → replan `540 / 9`) | `60.0` | **5/5** (`divide(540,0)→err→replan→60.0`) | **5/5** (`60.0`) | `0/5` (`9.0`) |
| **FQ15** | EN | Long ~220-token memo (`315 - 128`, >48-tok wall!) | `187.0` | `0/5` (`2.46` — see §4) | `0/5` | `0/5` (truncated at 48t, `443.0`) |

---

## 4. Honest White-Box Analysis of the 2 Remaining Misses (`FQ04`, `FQ15`)

1. **`FQ04` (Chinese Singular Measure Word `"一张"`):** In `"每人发一张90元的coffee券"`, the number grounder extracted `"一"` as `1.0`, producing `known_values = [5.0, 4.0, 1.0, 90.0]` instead of `[5.0, 4.0, 90.0]`, and the policy multiplied `1.0 * 90.0 = 90.0`. Adding a general Chinese unit-classifier guard for `"一 + [张/件/份/个] + <num>"` before currency amounts will resolve this structurally in M14.
2. **`FQ15` (Long-Context Narrative Semantics at ~220 Tokens):** Unlike frozen M12 (which silently truncated `FQ15` at token 48 and lost the prompt), `M13BiAttnFlash` processed the entire narrative with **`0.0%` OOV** and grounded `[315.0, 128.0]` accurately — demonstrating complete elimination of the 48-token capacity wall. However, amidst 200+ words of novel finance-committee prose, the 1-layer Bi-GRU predicted `divide(315, 128) = 2.4609` rather than `subtract(315, 128) = 187.0`. Deepening the encoder (2-layer Bi-GRU or compact RoPE Transformer) with broader long-narrative multi-op prose is the concrete M14 target.

---

## 5. Interactive Artifacts & Verification
- White-Box HTML Viewer (M13 Flash seed 43 on all 15 questions + Turn 2): `reports/m23-uir/m13-final-challenge-artifacts/m13_final_challenge_whitebox_viewer.html`
- Raw JSON Traces: `raw_traces_M13_BiAttnFlash_seed43.json`, `raw_traces_M13_BiAttnCompact_seed29.json`, `raw_traces_M12_FlashA_seed29_frozen.json`, `raw_traces_P2_0_AltEncoder_combined.json`, `raw_traces_P1_0_rule.json`.
