# NLA M13 — Phase 1 White-Box Forensics Report (`m13-whitebox-forensics-report.md`)

**Audited Baseline (`E0`):** Frozen `m12-FlashA-condD_c1-seed29-epoch10.pt` (SHA-256 `51fcabfe08acb69c98b46d2cf9f6149e17c60bf1fc0dcef66a96ef72f3094810`) + `m12_shared_tokenizer.json` (SHA-256 `d09c6f9dabfc8f46fa56170f3bc070e9d0e23adaf5e2a10f011fbcc7de106310`).  
**Artifacts:**
- `training/nla/m23-uir/diagnostics/trace_inspector.py`
- `reports/m23-uir/m13-challenge-artifacts/e0_whitebox_traces_seed29.jsonl`
- `reports/m23-uir/m13-challenge-artifacts/e0_whitebox_trace_viewer_seed29.html`
- `reports/m23-uir/m13-challenge-artifacts/e0_causal_audit.json`
- `reports/m23-uir/m13-challenge-artifacts/m13_whitebox_traces_seed43.jsonl` & `m13_whitebox_trace_viewer_seed43.html`

---

## 1. White-Box Instrumentation Guarantees
`trace_inspector.py` inspects both frozen M12 (`--mode m12`) and new M13 (`--mode m13`) checkpoints end-to-end on raw natural-language strings with **zero gold JSON or oracle hints**:
- **Zero-Perturbation Invariance:** Verified `instrumentation_invariance_max_abs_diff == 0.0` against an uninstrumented forward pass for both M12 and M13 (unit-tested in `diagnostics/m13_tests.py`).
- **Strict Honesty on Attention:** Frozen M12 `FlashTextEncoder` has **no attention mechanism**; `trace_inspector.py` literally outputs `"attention_weights": "NOT_EXPOSED"` (never fabricated). M13 `M13BiAttnFlash` and `M13BiAttnCompact` expose genuine 4-head attention weights (`"exposes_attention": true`).

---

## 2. Quantified Root Causes (`A`–`E`) Behind M12's Real-World Collapse

Frozen M12 scored **97.6%** on `m12_acceptance` under oracle state features, **65.75%** (`549/835`) on `m12_acceptance` raw strings, and collapsed to **27/75 (36.0%, 2/15 exact)** on the retired M12 15-question challenge (`m12-retired-15-question-challenge.md`). White-box forensics isolated **five interacting structural root causes**:

| Root Cause | Quantitative Forensic Measurement (`e0_causal_audit.json`) | Direct Failure Mechanism |
|---|---|---|
| **A. Closed Vocabulary & OOV Collapse** | `V = 796` (`s6_train` 299 ∪ `m12_train` 644 + 5 specials). Missing `%`, `零`, `+`, `=`, `×`, `￥`. **30.1% mean OOV** on real-world prompts. **3/9 EN contrast pairs** (`increase`/`decrease`, `buy`/`sell`, `before`/`after`) collapsed identically to `<unk>`. `m23_tokenizer.py:62` only lowercased `tok.isalpha()`, leaving `"There's"` un-lowercased. | Opposite operations map to identical token-ID sequences; percentages and negative words vanish into `<unk>`. |
| **B. Number Grounding & Slot Order Mismatch** | Gold `known_values` disagreed with `_NUM_RE` raw extraction on **11.52% of `s6_acceptance`** and **9.43% of `stage5_natural`**. No negative-sign, percentage, fraction, multiplier, or EN/ZH word-number normalization. | Off-by-1 operand-slot shifts (`ref_0`/`ref_1`) silently swap dividend/divisor or drop values altogether. |
| **C. Hardcoded 48-Token Wall & Unpacked GRU Pad-Decay** | **28 legacy files** hardcoded `MAX_TOKEN_LEN=48` (46 usable content tokens + `<bos>`/`<eos>`). Unpacked GRU updated its hidden state across `<pad>` zeros: `"Add 12 and 8."` cosine similarity decayed from **`0.5787` (`L=48`) → `0.4257` (`L=512`)**; `Q02` decayed **`1.0000` (`1.43ms`) → `0.7902` (`11.96ms`)**. Early-to-late token gradient ratio collapsed to **`0.0394` (`L=48`) – `0.0617` (`L=512`)**. | Longer user requests were silently truncated (losing numbers & questions); even short inputs suffered severe pad-state decay and vanished early-token gradients. |
| **D. Missing Clarification Gate, Head Contradiction & Stateless Turns** | `EpisodeSimulator` ignored `missing_info`/`ambiguity` predictions and forced tool execution anyway; independent `num_outputs` vs `parsed_types[0..3]` heads contradicted without recovery; zero persistent multi-turn slot memory. | Premature hallucinations on underspecified requests (`Q12`/`Q13`); dropped secondary outputs; inability to resume on Turn 2. |
| **E. Narrow Training Distribution & TS Verifier Vulnerability** | `m12_train` had `max_len = 44` tokens and lacked signed numbers, percentages, multi-turn corrections, and long narratives. Independently, `src/lib/nla/m22/plan-verifier.ts` entered an infinite loop on `NaN` in `hcfOf`/`lcmOf`. | Brittle template memorization + deterministic runtime hang risk on malformed numeric plans. |

---

## 3. Before vs. After White-Box Signature (`E0` Frozen M12 vs `M13BiAttnFlash seed 43`)

| White-Box Signal | Frozen M12 (`e0_whitebox_traces_seed29.jsonl`) | M13 Winner (`m13_whitebox_traces_seed43.jsonl`) |
|---|---|---|
| Instrumentation invariance `max_abs_diff` | `0.0` | `0.0` |
| Attention weights | `"NOT_EXPOSED"` | Genuine 4-head attention (`EXPOSED`) |
| Pad invariance (`L=16` vs `L=512` cos) | `0.4257` (catastrophic decay) | `1.000000` (exact packed invariance) |
| Early/late gradient ratio at `L=512` | `0.0617` | `0.963` |
| OOV rate on real-world prompts | `30.1%` | `0.00%` |
| Truncation on `>48` / `>512` prompts | Silent truncation at 48 | Full 512 capacity + explicit `input_overflow` above 512 |
