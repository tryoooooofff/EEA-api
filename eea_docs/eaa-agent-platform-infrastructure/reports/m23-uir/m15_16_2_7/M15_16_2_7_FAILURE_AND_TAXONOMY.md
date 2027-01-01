# M15.16.2.7 Per-Role Error Taxonomy & Failure-Mode Engineering Analysis

## 1. Per-Role Exact / Partial / Miss Breakdown (`s44 zh_rebal`, `D5.2`)

| Split | Role | Exact | Partial | Miss | Status Acc | Polarity Acc |
|---|---|---:|---:|---:|---:|---:|
| `Dev120` | `source` | 0.6167 | 0.3583 | 0.0250 | 0.9917 | 1.0000 |
| `Dev120` | `theme` | 0.7000 | 0.2833 | 0.0167 | 0.9917 | 1.0000 |
| `Dev120` | `destination` | 0.7417 | 0.2417 | 0.0167 | 0.9917 | 1.0000 |
| `Dev120` | `predicate` | 0.5250 | 0.3250 | 0.1500 | 0.9917 | 1.0000 |
| `Sealed200` | `source` | 0.6400 | 0.2700 | 0.0900 | 1.0000 | 1.0000 |
| `Sealed200` | `theme` | 0.7400 | 0.2550 | 0.0050 | 1.0000 | 1.0000 |
| `Sealed200` | `destination` | 0.8500 | 0.1100 | 0.0400 | 1.0000 | 1.0000 |
| `Sealed200` | `predicate` | 0.4800 | 0.3450 | 0.1750 | 1.0000 | 1.0000 |
| `Blind160` | `source` | 0.6188 | 0.2687 | 0.1125 | 1.0000 | 1.0000 |
| `Blind160` | `theme` | 0.7875 | 0.2125 | 0.0000 | 1.0000 | 1.0000 |
| `Blind160` | `destination` | 0.7312 | 0.1688 | 0.1000 | 1.0000 | 1.0000 |
| `Blind160` | `predicate` | 0.3688 | 0.3312 | 0.3000 | 1.0000 | 1.0000 |

## 2. Diagnostic Failure Modes Discovered & Fixed During M15.16.2.7

1. **Substring `op_id` Collision Inside Distractor Snippets (Fixed in Phase 1):** Distractor log lines citing `[DEV-XXXX]` caused `build_focused_evidence_text` to fill `top_k` with distractors; fixed via explicit `DIST_CUES` stripping + `[op_id]` line prioritization (`+0.27 F1`).
2. **Deterministic Chinese Override & Verb-Gap Regex Failure (Fixed in Phase 3):** `det_parse_long_evidence` initially missed 2-char Chinese verbs between `从/由 <src>` and `<num+theme>` and treated `撤销发往...改由...` overrides as `NEGATIVE`; fixing regex & polarity rules brought `det_only` polarity/status in line without changing neural weights.
3. **Unbounded Multi-Step Recurrent Drift Beyond `d=4` (Fixed in `D3`):** Raw `alpha=0.35` updates collapsed `d=1->32` from `0.8122` to `0.3386 F1` (`98.3%` oscillation). Damped updates (`alpha=0.08, decay=0.75`) hold `d=32` at **`0.8118 F1` (`0.28%` oscillation)**.
4. **Cached INT8 `256 MB` `--as` Virtual-Address Limit in 240-Pass Soak (Fixed in `D4A`):** Caching all `19.17 MB` INT8 weights as FP32 (`~70 MB`) plus glibc/OpenBLAS virtual arena pushed `VmSize` over `256 MB --as`. Switching to **INT8 streaming (`cache_dequant=False`)** drops `VmHWM` to **`105.94 MB`** (`256 MB` OK, `0` leak over 240 docs); alternatively **INT8 cached passes at `384 MB`** (`VmHWM=152.63 MB`) and **INT4 cached passes at `256 MB`** (`VmHWM=152.54 MB`).
5. **Primary Remaining Bottleneck (`predicate` Span Exactness):** While `status_acc` (`99.17–100%`) and `polarity_acc` (`100%`) are near ceiling and `theme`/`destination`/`source` reach `62–85%` exactness, `predicate` exactness (`36.9–52.5%`) accounts for most non-EM errors—primarily multi-word override verbs and Chinese character-boundary shifts caused by `S2-12M`'s `5.01%` Chinese byte-fallback.
