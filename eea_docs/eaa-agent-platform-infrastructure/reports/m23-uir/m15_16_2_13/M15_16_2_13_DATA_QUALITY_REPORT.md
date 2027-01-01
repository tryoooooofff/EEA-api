# NLA M15.16.2.13 — Data Quality, Dedup & Contamination Audit Report

- **Status**: `TARGET REACHED — 1B+ VALIDATED TOKENS`
- **Combined Validated Tokens**: `1,054,008,355` (`107` `uint16` shards, `1,496,826` exact `BOS..EOS` documents)
- **Real vs Synthetic**: `879,916,860` Real (`83.48%`) vs `174,091,495` Synthetic Verified + Agent-Authored (`16.52%`, well below the `35%` limit)
- **Frozen Tokenizer**: `nla_bilingual_spm32k.model` (`V=32,768`, SHA-256 `0ab21315b665b0847197dd08c248d445795d3495bd7b4e1913cae7d646dfe013`, `<unk>=0`, `<pad>=0`, `max_id=32767`)

## 1. Multi-Layer Filtering & Deduplication Summary
| Filter / Guard | Documents Rejected | Notes |
|---|---:|---|
| Exact Normalized Blake2b Duplicate (cross-corpus vs M15.16.2.12 + M13) | 43,696 | Normalized whitespace/case hash |
| 64-bit 4-Band SimHash LSH Near-Duplicate (`Hamming <= 3`) | 57,778 | Seeded from all 205,816 M15.16.2.12 docs + streaming M13 |
| Validation Split Overlap (`val_clean.jsonl`) | 612 | Strict validation-only preservation |
| Eval / Heldout / Sealed / Blind 13-gram Contamination | 0 | `0` post-shard leaks in 5,005 stratified decoded docs |
| Math SFT Overlap (`math_sft_validated.jsonl`) | 0 | Keeps Stage-1/2 SFT disjoint from Stage-0 |
| Low Alphanumeric/CJK Ratio (`< 0.30`) | 1,913 | Drops boilerplate/punctuation noise |
| Repetitive Lines (`unique/nonempty < 0.38`) | 2,080 | Drops degenerate tables/logs |
| Too Short (`< 100` chars) | 355 | Drops stubs |

## 2. Domain & Language Distribution (`1,054,008,355` Tokens)
| Domain | Tokens | Share (%) | Target Guidance |
|---|---:|---:|---:|
| `math` | 292,446,745 | 27.75% | 40% |
| `general` | 283,423,928 | 26.89% | 25% |
| `science` | 165,951,639 | 15.74% | 15% |
| `logic` | 150,970,869 | 14.32% | 10% |
| `code` | 138,323,259 | 13.12% | 5% |
| `instruct` | 22,891,915 | 2.17% | 5% |

| Language | Tokens | Share (%) |
|---|---:|---:|
| `bilingual` | 156,540,839 | 14.85% |
| `en` | 786,349,071 | 74.61% |
| `mixed` | 27,166 | 0.0% |
| `zh` | 111,091,279 | 10.54% |

## 3. Top 25 Contributing Sources
| Source ID | Kept Docs | Kept Tokens | Share (%) | License (SPDX) |
|---|---:|---:|---:|---|
| `ni_permissive_en_zh` | 304,836 | 224,015,859 | 21.254% | Apache-2.0 / MIT / CC-BY-4.0 / CC0 / PD (task-level verified) |
| `m15_16_2_12_baseline_shards_000_015` | 205,816 | 151,811,648 | 14.403% | Permissive Multi-Source (CC0/PD/MIT/Apache-2.0/BSD/CC-BY-4.0) |
| `bigbench_full` | 185,450 | 138,282,108 | 13.12% | Apache-2.0 |
| `doocs_leetcode` | 14,881 | 28,765,197 | 2.729% | CC-BY-SA-4.0 |
| `mathlib4_full` | 13,275 | 25,856,193 | 2.453% | Apache-2.0 |
| `golang_full` | 13,671 | 25,617,612 | 2.43% | BSD-3-Clause |
| `compositional_dag_m13` | 60,000 | 20,740,577 | 1.968% | Apache-2.0 (Fraction+SymPy verified) |
| `symbolic_sympy_m13` | 79,997 | 20,339,438 | 1.93% | Apache-2.0 (SymPy residual verified) |
| `freecodecamp_curr` | 19,034 | 19,982,806 | 1.896% | BSD-3-Clause |
| `deepmind_aqua_train` | 95,634 | 19,051,446 | 1.808% | Apache-2.0 |
| `calc_extrema_m13` | 38,691 | 18,445,130 | 1.75% | Apache-2.0 (SymPy residual verified) |
| `matrix3x3_m13` | 39,811 | 18,331,826 | 1.739% | Apache-2.0 (SymPy verified) |
| `formal_logic_m13` | 59,983 | 17,180,947 | 1.63% | Apache-2.0 (Simulator verified) |
| `finance_comp_m13` | 39,909 | 16,884,812 | 1.602% | Apache-2.0 (Exact rational verified) |
| `quant_science_m13` | 59,906 | 15,246,409 | 1.447% | Apache-2.0 (Dimensional/SI verified) |
| `classical_pd_zh` | 6,364 | 14,939,827 | 1.417% | Public-Domain (pre-1912 古文原文) |
| `nltk_data_permissive` | 6,247 | 14,124,407 | 1.34% | Public-Domain/CC-BY/MIT |
| `ms_sql_docs` | 9,803 | 12,915,473 | 1.225% | CC-BY-4.0 |
| `cockroachdb_docs` | 8,350 | 12,593,340 | 1.195% | CC-BY-4.0 |
| `geom3d_m13` | 39,977 | 12,520,284 | 1.188% | Apache-2.0 (SymPy verified) |
| `doris_website` | 7,096 | 11,707,437 | 1.111% | Apache-2.0 |
| `prob_bayes_m13` | 37,671 | 11,367,655 | 1.079% | Apache-2.0 (Fraction verified) |
| `chinese_xinhua` | 12,495 | 11,293,415 | 1.071% | MIT |
| `nodejs_docs` | 3,913 | 10,349,432 | 0.982% | MIT |
| `clickhouse_docs` | 5,221 | 9,076,824 | 0.861% | Apache-2.0 |

## 4. Verification Checks
- **Binary Shard Integrity**: Checked all `107` `train_shard_*.bin` files (`uint16`): `BOS == EOS` in every single shard (`1,496,826` total documents), `0` `<unk>`, `0` `<pad>`, `min_id=3`, `max_id=32767`.
- **M15.16.2.12 Baseline Parity**: `train_shard_000..015.bin` and all `shards_val/*` files match M15.16.2.12 SHA-256 checksums byte-for-byte.
- **Stratified Post-Shard Contamination Audit**: Decoded `5,005` random documents across `train_shard_016..106.bin` and verified `0` leaks against `M15.16.2_Heldout140`, `sealed`, `blind`, and `val_clean.jsonl`.
- **Tokenizer Roundtrip**: Checked `300` decoded documents; `300/300` re-encoded identically (`100.00%`).
- **Agent-Authored Sample Audit**: All `20` hand-authored multi-paradigm problems passed SymPy/Fraction/simulator assertions and were inspected before sharding.
