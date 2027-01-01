# M1 — Cambridge IGCSE 0607 Syllabus Coverage & Scope Decision (MathBrainV2 / NLA-M22)

Source: *Cambridge IGCSE International Mathematics 0607 syllabus for examination in 2025, 2026 and
2027* (10 Core / 10 Extended content areas: Number, Algebra, Functions, Coordinate geometry,
Geometry, Mensuration, Trigonometry, Transformations and vectors, Sets, Probability, Statistics).

## Coverage decision (read this before the numbers in M3-M6)

The mission brief asks for "full Cambridge IGCSE 0607 notation coverage". Taken literally at the
*execution* level (a model that can actually solve a trigonometry, vector-transformation, or
set-theory question) this is a multi-month curriculum-design and training undertaking, not
something addable to an already-deployed 369K-parameter word-problem planner's replacement in one
mission. Rather than silently narrowing scope without saying so (the exact failure mode M2.1's own
reports are explicit about avoiding), the scope is split on a measurable line and both halves are
tracked:

- **Tokenizer-level coverage (this milestone, M1): full.** `math-symbol-inventory.json` enumerates
  at least one token type for every one of the 10 numbered content areas, Core and Extended, and the
  tokenizer built in this milestone (`m22_tokenizer.py`) actually recognizes and correctly segments
  every surface form listed — verified with unit tests, not just declared in the JSON.
- **Executor-level coverage (M2-M6, the trained model): the "core-executable" subset of the
  inventory** — a strict superset of M2.1: signed integers, decimals, fractions (including ZH mixed
  numbers), percentages (of-a-base, increase/decrease), ratios, standard form, HCF/LCM, time/speed
  problems, simple algebraic substitution into a formula, rectangle/square area and perimeter,
  simple favourable/total probability, and arithmetic mean. This is 27 of the 48 token types in the
  inventory (the `coreExecutableCount` field), spanning Number, Algebra (substitution only, not
  equation-solving), Mensuration (rectangle formulas only), Probability (simple ratio only), and
  Statistics (mean only).
- **Explicitly tokenizer-only, not executed, in this generation**: full equation-solving (beyond
  substitution), sequences, functions, coordinate geometry, full geometry (angles, congruence,
  non-rectangle mensuration), trigonometry, vectors/transformations, set operations, and statistics
  beyond the mean. These are recognized as tokens (so a future MathBrainV3 does not need a second
  tokenizer) but MathBrainV2 v1 will correctly report `unsupported` on a word problem that needs one
  of them, rather than guessing — the same "spuriously-wrong-but-confident" failure mode this whole
  mission line already treats as the worse failure than an honest abstain.

## Content-area-by-content-area mapping

| # | 0607 area (Core/Extended) | MathBrainV2 v1 tokenizer | MathBrainV2 v1 executor |
|---|---|---|---|
| 1 | Number | Full: int/decimal/fraction/percent/ratio/standard-form/HCF-LCM/time/speed | Full (all of the above) |
| 2 | Algebra | Variables, `=`, powers, roots, substitution cue, linear-equation cue, sequence cue | Substitution into a given formula only |
| 3 | Functions | `f(x)` notation, domain/range vocabulary | Not executed |
| 4 | Coordinate geometry | Coordinate pairs, gradient/midpoint cues | Not executed |
| 5 | Geometry | Angle, shape names, congruence/similarity | Not executed |
| 6 | Mensuration | Area/perimeter/volume cues, pi, length/mass/money units | Rectangle/square area & perimeter only |
| 7 | Trigonometry | sin/cos/tan tokens | Not executed |
| 8 | Transformations and vectors | Vector notation, transformation-name vocabulary | Not executed |
| 9 | Sets | Set braces, ∩ ∪ ⊂ ∈ ∅ | Not executed |
| 10 | Probability | Probability cue, `P(A)` | Simple favourable/total ratio only |
| 11 | Statistics | Mean/median/mode/range cues | Arithmetic mean only |

## Why this split is the right trade for this mission

1. M2.1's entire documented failure history (see `reports/m22/M0-baseline-audit.md` §4) is about a
   369K model failing to generalize *within* plain four-operation arithmetic word problems — adding
   geometry/trigonometry/vectors to a still-small (1.2-1.5M) model's training burden before that
   foundation is solid would reproduce the same "patched one family, regressed the rest" pattern the
   mission's own hand-off explicitly flags as the thing to stop doing.
2. The dataset-integrity requirements (family-based split, locked test set, three-stage independent
   verification, ≥200-question manual audit) apply per content family — spreading a fixed
   ~15,000-row budget across 11 content areas instead of the Number/Algebra/Mensuration/
   Probability/Statistics core would leave every family with too few rows to learn or to audit
   meaningfully.
3. The tokenizer doing full recognition now means the *dataset generator* for a later milestone
   (trigonometry, vectors, etc.) does not need new tokenizer work, only new templates and an
   executor extension — the inventory is deliberately future-proofed even though execution is not.

## Deliverables produced by this milestone

- `training/nla/m22/math-symbol-inventory.json` — the full 38-token-type inventory above, machine-readable.
- `training/nla/m22/scripts/m22_tokenizer.py` — the math-aware tokenizer (EN/ZH, numbers, operators, units, variables).
- `training/nla/m22/scripts/test_m22_tokenizer.py` — unit tests exercising every token type's surface forms from the inventory.
