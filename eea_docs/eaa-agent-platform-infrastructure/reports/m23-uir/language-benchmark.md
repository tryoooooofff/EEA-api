# Language Benchmark — NLA "M11 Unified Intelligence Research"

> **PATH REDIRECTION NOTICE (restated).** Requested paths `training/nla/m11/` / `reports/m11/` are
> occupied by the unrelated, completed "NLA M1.1" milestone. This is the requested
> `language-benchmark.md`, produced instead under `reports/m23-uir/`.

**Status: Completed** for the metrics this pilot's data/task can support; **Blocked** for the metrics
that require capabilities this synthetic dataset does not exercise (see Sec 3). All numbers are from
the free-running evaluator (`m23_evaluator.py --split test`), test-split, disjoint wording/names from
train/validation — see `300k-pilot-experiments.md` Sec 2.

## 1. What this benchmark measures here

The directive's full Language benchmark (Part IX) specifies Intent Macro-F1, Entity Span F1, Relation
Exact, and Quantity Role Exact. This pilot's bounded design (Part V/XI: numbers are pre-detected
`known_values`, never extracted from raw text by the model) means Entity Span F1 and Quantity Role
Exact are **not applicable at pilot scale** — there is no span-detection task in this dataset, by
design (mirroring `m21`/`m22`'s existing convention of receiving numbers as already-detected slots).
What IS directly measured is the core "how many independent outputs does this request ask for, and of
what type" understanding task (the `parsed_types` head, i.e. the "parse"/`understand` step), which is
this pilot's practical stand-in for Intent classification, evaluated multi-label (since a request can
ask for more than one thing at once — exactly the capability PlannerV1/V2 structurally lack).

## 2. Results (free-running, test split, n=420 rows)

### 2.1 Intent Macro-F1 (output-type classification, matched positions, 9 non-"none" classes)

| Arch | seed 17 | seed 29 | seed 43 | mean |
|---|---:|---:|---:|---:|
| A | 0.426 | 0.328 | 0.546 | 0.433 |
| B | 0.209 | 0.503 | 0.484 | 0.399 |
| C | 0.314 | 0.544 | 0.438 | 0.432 |

All three architectures land in a similar 0.40–0.43 mean band; seed-to-seed variance (e.g. B:
0.209–0.503) again exceeds the between-architecture spread, consistent with
`300k-pilot-experiments.md` Finding 2's "Inconclusive at n=3 seeds" verdict.

### 2.2 Output-count understanding (multi-output completeness, language side)

From `300k-pilot-experiments.md` Sec 6, `output_count_match_rate` (did the model correctly determine
HOW MANY independent outputs the request contains, regardless of whether it later resolved them
correctly): mean 0.630 (A), 0.617 (B), 0.590 (C) — i.e. **the language side gets the output COUNT right
roughly 59–63% of the time** on disjoint test wording, the single most directly relevant number for
"can this system even notice a multi-request input," which is the exact capability PlannerV1/V2 lack
entirely (their architecture cannot represent more than 1 output at all, i.e. their equivalent score on
this metric would be bounded at the fraction of test rows that only ever ask for 1 output).

### 2.3 Per-family language understanding (single-output vs multi-output, best single run: C seed 17)

| Family | output_count_match | type_accuracy |
|---|---:|---:|
| single_step_en | 1.000 | 0.886 |
| single_step_zh | 1.000 | 0.543 |
| multi_output_pair (gcd+lcm) | 0.000 | 0.000 |
| multi_output_stats (mean/median/range) | 0.000 | 1.000 |
| multi_question (2 independent asks) | 0.000 | 0.000 |
| mixed_language (ZH+EN in one sentence) | 0.486 | 0.000 |

Single-output understanding (EN and ZH) is solid; multi-output and mixed-language understanding is
weak-to-absent on this disjoint test wording — this is the main, honestly-reported language-side gap
(see `300k-failure-analysis.md` Sec 3 for ranked hypotheses on fixing it).

## 3. Not applicable / Blocked at pilot scale

- **Entity Span F1, Quantity Role Exact** — Blocked: this pilot's numbers are pre-detected
  `known_values`, not extracted from raw text by the model. Would require a genuinely different task
  (character/token-span labeling) not currently in `m23_dataset.py`; in scope for Pro stage design only.
- **Relation Exact** (e.g. "which number belongs to which sub-question") is partially covered by the
  `dependent_two_output`/`multi_question` families' `output_count_match`/`type_accuracy` numbers above
  (both at 0.000 across all seeds/architectures — see `300k-failure-analysis.md` Sec 3), but a dedicated
  Relation-Exact metric (matching OPERANDS to the correct sub-question, not just type/count) was not
  separately computed this session; flagged as a gap for the next evaluation pass.
- **Colloquial/open-vocabulary generalization** is explicitly out of pilot scope per Part XVIII item 18
  (reserved for Pro). The 3-wording-per-family dataset tests template-level, not open-domain,
  generalization.
