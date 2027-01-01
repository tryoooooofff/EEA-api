# Stage 5 Part V — Real-World Natural Expression Benchmark

## 1. Construction

`s5_natural_benchmark.py` generates a frozen, bilingual (en/zh), 350-row benchmark (50 per category ×
7 categories, within the required 300–500 range), with a fixed seed (9001) for reproducibility. Unlike
every other Stage 5/Stage 4 split, this benchmark was built from a **separate, lighter-weight
generator that never appears anywhere in `s5_dataset.py`** — no family name, template string, or
generation logic is shared with the training/dev/acceptance splits, specifically so that strong
performance here cannot be explained by template-level memorization. Each row supplies only
`text`/`language`/`known_values`/gold `requested_outputs` — there is no gold trajectory at all; the
model is evaluated by fully free-running rollout via the unmodified `s5_evaluator.EpisodeSimulator`/
`score_episode` machinery (`s5_natural_eval.py`), on exactly the same terms as every other split.
Language balance: 184 English rows, 166 Chinese rows. 350-row sha256 recorded at generation time
(`ccc9d7958dad...3394`) for the same freeze discipline as `s5_acceptance.jsonl`.

### 1a. The 7 required categories, with one example each (from the generated file)

| category | example |
|---|---|
| `multi_answer_single_sentence` | "Sofia picked 48 apples and 35 oranges; I want the total fruit count plus just how many more apples than oranges." |
| `colloquial_informal` | "lol ok so if u take 44 away from 19 whats left" |
| `multi_condition_dependent` | "If I buy 5 shirts at $9 each and 2 hats at $4 each, tell me what I'd pay altogether and separately just for the shirts." |
| `paraphrase_invariance` | 5 independent surface phrasings per underlying computation (e.g. "What do you get when you add 41 and 12?" / "41 and 12 together make what?" / ...), each scored independently |
| `near_miss_semantic_trap` | "This isn't about multiplying -- just divide 41 by 9 please." |
| `insufficient_info_abstain` | "I need the range of my numbers." (zero numbers supplied — correct answer is `status=unresolved`) |
| `ambiguous_requiring_clarification` | "I've got 15, 28 and 4 -- combine two of them somehow." (numbers present, but operation/selection underspecified — correct answer is `status=unresolved`) |

## 2. Two-metric reporting (Part I item 2 requirement)

Per the directive, both metrics are reported and kept separate because they answer different
questions: **per-output accuracy** (of all individual requested-output positions across the benchmark,
what fraction are entirely correct — generous partial credit per row) vs. **strict completeness** (of
all rows, what fraction got every single requested output exactly right — `score_episode`'s
`exact_match`, no partial credit).

### 2a. Overall, by architecture (mean across seeds 17/29/43)

| architecture | mean per-output accuracy | mean strict completeness |
|---|---:|---:|
| A | 0.357 | 0.312 |
| A+ | 0.304 | 0.282 |
| B+ | 0.288 | 0.255 |
| C+ | 0.345 | 0.330 |

Full source: `checkpoints/stage5/natural-expression-evaluation-report.json`.

### 2b. Per-category breakdown, Architecture A (representative — full per-architecture tables in the
JSON report), per-output accuracy / strict completeness, mean across 3 seeds

| category | per-output accuracy | strict completeness |
|---|---:|---:|
| `insufficient_info_abstain` | **1.000** | 0.707 |
| `paraphrase_invariance` | 0.560 | 0.547 |
| `colloquial_informal` | 0.420 | 0.420 |
| `multi_condition_dependent` | 0.247 | 0.247 |
| `multi_answer_single_sentence` | 0.237 | **0.000** |
| `near_miss_semantic_trap` | 0.267 | 0.267 |
| `ambiguous_requiring_clarification` | **0.000** | **0.000** |

(All 4 architectures show the same qualitative pattern across categories — see §3.)

## 3. Cross-architecture, cross-category findings

- **`ambiguous_requiring_clarification` scores exactly 0.000 for every architecture and every seed, with
  zero exceptions (12 of 12 combinations).** The model never correctly identifies this category's
  defining signal (enough numbers present, but operation/selection genuinely underspecified) as
  requiring abstention — it always guesses a concrete operation instead. This is a clean, total,
  reproducible failure, not noise, and should be treated as the single highest-priority open item from
  this benchmark.
- **`multi_answer_single_sentence` has *strict* completeness of exactly 0.000 for every architecture and
  every seed (12 of 12), despite non-zero *per-output* accuracy (0.0–0.41)** — the model sometimes gets
  one of the two requested outputs right, but never both simultaneously for a single naturally-phrased
  multi-answer sentence. This directly diagnoses the failure mode Part I item 2 anticipated for this
  category: producing a plausible subset of what was asked, not the complete answer.
- **`insufficient_info_abstain` per-output accuracy is 1.000 for every architecture and every seed** —
  when a request references an operation but supplies literally zero numbers, every architecture
  reliably recognizes it cannot answer and marks the output `unresolved`. Strict completeness is lower
  and more variable (0.2–1.0) only because some rows in this category ask for abstention on a specific
  output type the model under- or over-predicts the *count* of pending outputs for, not because the
  abstention judgment itself is wrong.
- **`multi_condition_dependent` is highly seed-volatile** (0.000 for most seeds, but A seed 29 and C+
  seed 29 both score 0.62–0.74) — no architecture handles this category reliably.
- **`paraphrase_invariance` and `near_miss_semantic_trap` and `colloquial_informal` all show moderate,
  non-zero, but inconsistent success (0.08–0.88 depending on arch/seed)** — genuine partial natural-
  language generalization is present (these sentences share no template with any training family), but
  it is not yet reliable enough to call "demonstrated" in the strong sense Gate Criterion 5 requires.

## 4. Verdict on Gate Criterion 5 ("natural language generalization demonstrated by the winning
architecture")

Since `stage5-arch-aplus-and-ablation-study.md` §3 found **no architecture reproducibly wins** Gate
Criterion 2, there is no single "winning architecture" to assess Criterion 5 against. Taking the
Dev-Validation/Natural-Benchmark leader (Architecture A, §2a) as the most defensible current default:
A does show real, non-template generalization on 5 of 7 categories (`insufficient_info_abstain`,
`paraphrase_invariance`, `colloquial_informal`, `near_miss_semantic_trap`, partially
`multi_condition_dependent`), but **fails completely and reproducibly on 2 of 7**
(`ambiguous_requiring_clarification` at 0.000 everywhere, and `multi_answer_single_sentence`'s strict
completeness at 0.000 everywhere). **Gate Criterion 5 is therefore NOT MET** — natural-language
generalization is partially but not fully demonstrated, with two specific, named, reproducible failure
categories that any Stage 6 iteration should treat as required follow-up targets, not as acceptable
residual noise.
