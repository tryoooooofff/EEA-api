# M14 Stage 2 — Stage 2: Symbol-Preserving Bilingual Tokenizer (`12K` vs `24K` vs Legacy `T5`)

**Generated At (UTC):** `2026-11-29T16:24:18Z`  
**Implementation:** `training/nla/m23-uir/m14/stage2/s2_tokenizer.py` (`Stage2BilingualTokenizer`)  
**Training & Audit Script:** `training/nla/m23-uir/m14/stage2/stage2_train_tokenizers.py`  
**Saved Tokenizers:**
- Primary (`12K`): `training/nla/m23-uir/m14/stage2/tokenizers/s2_bilingual_12k.json` (`SHA-256: fbe3424c94189238...`)
- Extended (`24K`): `training/nla/m23-uir/m14/stage2/tokenizers/s2_bilingual_24k.json` (`SHA-256: bfd1caec003bd0a2...`)
- E5 Mapping Manifests: `tokenizers/mapping_12k_e5.json`, `tokenizers/mapping_24k_e5.json`  
**Machine-Readable Report:** `training/nla/m23-uir/m14/stage2/artifacts/stage2_tokenizer_report.json`

---

## 1. Executive Summary & Tokenizer Selection

Stage 2 trained and evaluated both **`12K` (`V = 12,288`)** and **`24K` (`V = 24,576`)** symbol-preserving bilingual BPE tokenizers strictly on the document-disjoint `s2_corpus_train.jsonl` split (zero validation, test, or benchmark exposure) against the frozen legacy E5 `T5_symbol_preserving` tokenizer (`V = 2,172`).

**Key Breakthroughs:**
1. **Chinese Byte-Fallback Collapsed by `22.9×`:** On held-out natural Chinese test prose, legacy `T5` shattered **`57.26%`** of tokens into `<b_xx>` UTF-8 bytes (`1.493 tokens/char`). `S2-12K` cuts Chinese byte fallback to **`2.50%`** (`-54.76` percentage points) and compresses Chinese to **`0.797 tokens/char`** (`46.6%` shorter sequences, `1.87×` better compression).
2. **Overall Held-Out Byte Fallback Dropped `33.3×`:** Overall test byte fallback drops from **`20.00%`** (`T5`) to **`0.60%`** (`S2-12K`, with English at **`0.084%`** and bilingual-mixed at **`0.488%`**).
3. **`100.0%` Atomic Math-Symbol Preservation & Lossless Roundtrip:** Both `S2-12K` and `S2-24K` pass **`30/30`** atomic `T5_MATH_SYMBOLS` tests (even directly adjacent to digits such as `3:5`, `24÷6`, `35.9−12.45`), **`150/150`** exact lossless roundtrips across Phase 5 (60Q), 8Q Practical, Stage 2 Benchmarks, and Unicode edge cases, and **`150/150`** exact monotonic character-offset integrity checks.
4. **Primary Selection — `S2-12K` (`12,288` vocab):** Compared to `S2-24K`, `S2-12K` already delivers >97% of the byte-fallback elimination while saving **`7.88M` parameters** (`-3.93M` embeddings, `-3.94M` untied MLM head), **`+24.4%` training throughput**, and **`-1.07 GiB` peak RAM** (verified in Stage 1 Compute Audit). `S2-24K` is saved and E5-mapped for future GPU-scale `24M–50M` runs.

---

## 2. Vocabulary Architecture & Symbol-Preservation Design

Both `S2-12K` and `S2-24K` enforce a strict deterministic vocabulary layout so E5 special IDs `0..19` align identically and math/unit operators can **never** shatter into bytes or merge with adjacent digits:

| ID Range | Count | Purpose | Guarantee |
|---|---:|---|---|
| `0..19` | 20 | Exact E5 core specials (`<pad>=0` .. `<corr_tag>=19`, incl. `<num_0>..<num_7>`) | 1-to-1 ID identity with `E5_CorefCombined-tokenizer.json` |
| `20..24` | 5 | `<mask>=20` + `T5_EXTRA_SPECIALS` (`<time_tok>`, `<date_tok>`, `<unit_rate_tag>`, `<unit_factor_tag>`) | Atomic pre-BPE matching |
| `25..67` | 43 | Full superset of `T5_MATH_SYMBOLS` + currency & compound units (`km/h`, `m/s`, `°C`, `°F`, `cm²`, `m²`, `:`, `÷`, `×`, `−`, `≤`, `≥`, `≈`, `→`, `≠`, `±`, `%`, `£`, `$`, `¥`, `€`, etc.) | Longest-match pre-BPE regex prevents any operator/digit gluing (`3:5` → `3`, `:`, `5`) |
| `68..323` | 256 | Lossless UTF-8 byte tokens (`<b_00>..<b_ff>`) | Zero `<unk>` collapse; 100% lossless roundtrip for arbitrary Unicode/emoji |
| `324..V-1` | `11,960` (`12K`) / `24,248` (`24K`) | Bilingual Metaspace (`▁`) BPE subwords (`limit_alphabet=4200`, `min_frequency=3`) | `7,760` (`12K`) / `20,048` (`24K`) native ZH+EN BPE merges trained strictly on `s2_corpus_train.jsonl` |

*(Note: `limit_alphabet=4200` intentionally reserves base character slots for the top ~4,200 ASCII + CJK characters so `S2-12K` devotes `7,760` slots to genuine multi-character Chinese words and English subwords rather than rare single glyphs, while rare glyphs roundtrip losslessly via `<b_xx>`.)*

---

## 3. Held-Out Test Benchmark: Legacy `T5` vs `S2-12K` vs `S2-24K`

Evaluated strictly on the held-out `s2_corpus_test.jsonl` split (`4,969` documents, `2,177,347` chars, `1,409` disjoint doc groups; legacy `T5` evaluated untruncated via `encode_m13_rel(..., max_len=4096)` for exact apples-to-apples comparison):

| Metric (Held-Out Test) | Legacy `T5` (`2,172`) | **`S2-12K` (`12,288`) [Selected]** | `S2-24K` (`24,576`) | `S2-12K` vs `T5` Delta |
|---|---:|---:|---:|---:|
| Total Test Tokens | `1,295,864` | **`970,974`** | `872,337` | **`-25.1%` fewer tokens** |
| Overall Chars / Token | `1.680` | **`2.242`** | `2.496` | **`+33.5%` compression** |
| Overall Byte Fallback (%) | `20.00%` | **`0.604%`** | `0.672%` | **`-19.40 pp` (`33.1×` drop)** |
| **ZH Tokens / Char** | `1.493` | **`0.797`** | `0.720` | **`-46.6%` (`1.87×` tighter)** |
| **ZH Byte Fallback (%)** | **`57.26%`** | **`2.504%`** | `2.780%` | **`-54.76 pp` (`22.9×` drop)** |
| **EN Tokens / Word** | `2.690` | **`2.328`** | `2.088` | **`-13.5%` tighter** |
| **EN Byte Fallback (%)** | `0.427%` | **`0.084%`** | `0.093%` | **`-0.34 pp` (`5.1×` drop)** |
| **Mixed Tokens / Char** | `0.751` | **`0.519`** | `0.468` | **`-30.8%` tighter** |
| **Mixed Byte Fallback (%)** | `28.10%` | **`0.488%`** | `0.532%` | **`-27.61 pp` (`57.6×` drop)** |

---

## 4. Symbol Preservation, Lossless Roundtrip & Offset Integrity Verification

| Verification Suite | `S2-12K` (`12,288`) | `S2-24K` (`24,576`) |
|---|---|---|
| Atomic `T5_MATH_SYMBOLS` preservation (`3{sym}5` probe for all 30 symbols) | **`30 / 30` (`100.0%`)** | **`30 / 30` (`100.0%`)** |
| Exact lossless roundtrip `decode(encode(x)) == x` (Phase 5 60Q + 8Q Practical + Stage 2 Benchmarks + Unicode/emoji/math edge cases) | **`150 / 150` (`100.0%`)** | **`150 / 150` (`100.0%`)** |
| Monotonic in-bounds character offset integrity `(char_start, char_end)` | **`150 / 150` (`100.0%`)** | **`150 / 150` (`100.0%`)** |

---

## 5. Explicit E5 Compatibility Mapping & Compositional Embedding Initialization

Both tokenizers ship explicit bidirectional mapping manifests (`tokenizers/mapping_12k_e5.json` and `tokenizers/mapping_24k_e5.json`) plus `compositional_warm_start_embeddings(...)` in `s2_tokenizer.py`:

| Mapping Direction & Category | `S2-12K` (`12,288`) | `S2-24K` (`24,576`) |
|---|---:|---:|
| **E5 (`2,172`) → S2**: Exact special tokens (`0..19`, `1880..1883`) | `24 / 24` | `24 / 24` |
| **E5 → S2**: Exact math/unit symbol tokens | `34` | `34` |
| **E5 → S2**: Exact UTF-8 byte tokens (`<b_00>..<b_ff>`) | `256 / 256` | `256 / 256` |
| **E5 → S2**: Exact lexical token match | `918` | `952` |
| **E5 → S2**: Multi-piece subword decomposition | `940` | `906` |
| **S2 → E5 Warm-Start**: Direct 1-to-1 E5 embedding lookup | `1,345` | `1,432` |
| **S2 → E5 Warm-Start**: Compositional mean of E5 char/byte embeddings + semi-orthogonal `80 → D_enc` projection | `10,943` | `23,144` |
