# NLA M13 — Tokenizer Benchmark & Bilingual Number Grounding Report (`m13-tokenizer-and-number-grounding-report.md`)

**Modules:** `training/nla/m23-uir/m13/m13_tokenizer.py`, `training/nla/m23-uir/m13/m13_number_grounding.py`  
**Artifacts:** `reports/m23-uir/m13-challenge-artifacts/tokenizer_5way_benchmark.json`, `training/nla/m23-uir/m13/eval_results/E2*.json`, `E7_cycle3_T4_weighted.json`, `E7_cycle4_regularized.json`

---

## 1. Static 5-Way Tokenizer Benchmark (`tokenizer_5way_benchmark.json`)

| Variant | Vocab Size | Mean OOV % (Real-World Prompts) | Mean Sequence Length | EN Semantic Contrast Pairs Collapsed (of 9) | Notes |
|---|---:|---:|---:|---:|---|
| `T0_legacy_m12` (`V=796`) | `796` | `30.1%` | `43.2` (clipped at 48) | `3 / 9` | Drops `%`, `零`, `+`, `=`, `×`, `￥`; fails `There's` |
| `T1_char_fallback` | `1,075` | `8.7%` | `78.4` | `0 / 9` | Word + char fallback; still incurs rare CJK OOV |
| `T2_bpe_subword` | `1,144` | `0.0%` | `83.6` | `0 / 9` | 0% OOV, but shatters English math verbs into 2-char pieces & inflates length |
| `T3_byte_fallback` | `527` | `0.0%` | `118.9` | `0 / 9` | Smallest vocab, longest sequences on CJK |
| **`T4_hybrid_subword_byte`** | **`1,702`–`1,880`** | **`0.0%`** | **`66.8`** | **`0 / 9`** | Atomic bilingual math/logic core lexicon + BPE subwords + lossless UTF-8 `<b_00>..<b_ff>` byte fallback |

---

## 2. Downstream Neural Ablation & The Cycle 3–4 Discovery

In `E2a`–`E2d` (unregularized 1-layer unidirectional `M13PackedFlashA`, `legacy_cap=4500`, seed 29), `T2_bpe_subword` initially led (`BenchB 86.7%`, `M12_ACC 38.0%`) over `T4_hybrid` (`BenchB 73.3%`, `M12_ACC 30.7%`). However, Cycle 2–4 white-box autopsies revealed **two deeper interactions**:

1. **Why `T2_bpe` stalled in Cycle 2 (`E7_cycle2_full`):** `T2_bpe` fragmented English math operators (`multiply`, `subtract`, `reduce`, `partition`, `quotient`) into subwords and inflated long prompts (`B30` overflowed at `514 > 512`).
2. **Why `T4_hybrid` unlocked dramatic gains ONLY after adding Training-Time Token & Byte-Fallback Dropout (`p = 0.08`):**
   - Without dropout, unseen characters/wrapper words (`评估`, `或者`, `审`, `列`, `端`) fell back to UTF-8 byte tokens `<b_xx>` whose embeddings had **never received gradient updates during training** (pure random initialization noise), perturbing the Bi-GRU hidden state.
   - Adding `--token-dropout 0.08` (randomly replacing 8% of regular non-number tokens during training with `<unk>` or random `<b_xx>` byte IDs) + `exec_loss_scale = 2.5` + `M13BiAttnFlash` caused `T4_hybrid_subword_byte` (`V=1,880`) to jump from **`M12_ACC 66.7%` / `Ret15Q 3/15`** (Cycle 3) to **`M12_ACC 73.0%–78.2%`**, **`BenchB 29/30 (96.7%)`**, **`BenchC 28–29/30 (93.3%–96.7%)`**, **`Ret15Q 10/15`**, and **`65/75 (13/15 exact)`** on the Brand-New Final Challenge — with **`0.00%` OOV** across every test split!

---

## 3. Bilingual Number & Symbol Grounding (`m13_number_grounding.py`)

Every numeric surface form is deterministically grounded in literal left-to-right text order into indexed tokens `<num_0>..<num_7>` (with kind tags `<neg_tag>`, `<pct_tag>`, `<frac_tag>`, `<mult_tag>` and explicit `<num_overflow>` above 8):

- **Supported Surface Forms:** Signed negatives (`-8`, `-12°C`, `零下8度`, `eight degrees below zero`), currency/decimals (`$120.50`, `¥85.00`, `￥90`), percentages (`20%` → `0.2`, `百分之二十`), Chinese `折` discounts (`打八折` → `0.8`), fractions (`3/4` → `0.75`, `half` → `0.5`, `quarter` → `0.25`), multipliers (`double`/`twice` → `2.0`, `triple` → `3.0`, `3×`), and EN/ZH spelled-out cardinals (`eight`, `twelve`, `十二`).
- **Cycle 1 Meta-Quantifier & Calendar Guard Discovery:** Early traces revealed that extracting discourse meta-quantifiers (`"two figures"`, `"all three"`, `"两项"`, `"这两个数"`, `"本周五天"`, `"这五天"`) injected spurious `2.0`/`3.0`/`5.0` operands, shifting subsequent slots off-by-1 and corrupting variadic `mean`/`median`/`range`. Adding `_EN_META_FOLLOW_RE`, `_ZH_META_FOLLOW_RE`, and Chinese demonstrative calendar guards raised exact multiset grounding match to:
  - **`m12_acceptance`:** **`835 / 835 (100.00%)`**
  - **`s6_acceptance`:** **`840 / 894 (93.96%)`**
- **Remaining Edge Case Observed in Final Challenge (`FQ04`):** Chinese singular measure phrase `"每人发一张90元的coffee券"` still grounded `"一"` (`1.0`) ahead of `90.0`; a targeted unit-classifier guard is logged for M14.
