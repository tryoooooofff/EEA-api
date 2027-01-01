# M3 — MathBrainV2 Dataset Generation Report

Status: **COMPLETE**. 15,010 generated, triple-verified word problems covering all 11 ops of the
M2 AST/DAG executor, split into train / validation / independent with per-family template and
name-pool leakage prevention.

## 1. Scope

M3 generates the training corpus for MathBrainV2 (`MathPlanV2`, the named-node DAG plan
representation built in M2). Every row is a `(text, numberSpans, plan, goldAnswer)` tuple where
`plan` is a real `MathPlanCandidateV2["plan"]` — i.e. the exact JSON shape the production
TypeScript pipeline (`verifyPlanV2` → `buildPlanV2Program` → `executeValidatedProgram`) consumes.

Generator: `training/nla/m22/scripts/m22_dataset.py`.
Independent TS cross-checker: `training/nla/m22/scripts/m22_ts_verify_dataset.ts`.
Output: `training/nla/m22/data/{train,validation,independent}.jsonl` + `dataset-manifest.json`.
Tests: `tests/nla-m22-dataset.test.ts` (5/5 passing, part of the standard regression run).

## 2. Families

19 registered `Family` templates (EN + ZH, 3 disjoint wordings per split each), one or more per
M2 op:

| Family | Op(s) exercised |
|---|---|
| `add_two`, `subtract_two`, `multiply_two`, `divide_two` | `add`/`subtract`/`multiply`/`divide` |
| `subtract_then_subtract`, `add_then_subtract`, `multiply_then_add` | chained binary ops (DAG, not single node) |
| `percent_of_base` | `percentOf` |
| `percent_increase`, `percent_decrease` | `percentChange` |
| `fraction_of_base` | `fractionOf` |
| `ratio_share` | `fractionOf` composed with an intermediate `add` node (`whole = a + b`) |
| `rectangle_area` | `rectangleArea` |
| `rectangle_perimeter` | `rectanglePerimeter` |
| `mean_of_three` | `mean` |
| `simple_probability` | `simpleProbability` |
| `hcf_two` | `hcfOf` |
| `lcm_two` | `lcmOf` |
| `speed_distance_time` | `speedDistanceTime` |

`lcm_two` was added during this milestone specifically to close the gap noted when M2 closed
(`lcmOf` was implemented in the executor but no dataset family exercised it yet).

Every family's `train`/`validation`/`independent` splits use three different sentence templates
and three disjoint name pools (`NAMES_EN`/`NAMES_ZH`, split-keyed), following the exact
leakage-prevention discipline already used by `training/nla/m21/scripts/m21_dataset.py`. A
dedicated unit test (`tests/nla-m22-dataset.test.ts`, "no leakage" case) asserts, over every row
actually generated, that no digit-normalized wording used in `train` reappears in `validation` or
`independent`, and likewise `validation` vs `independent`.

## 3. Three-stage verification (mandatory project discipline)

A row is only written to the output files if three independently-implemented computations of its
answer agree:

1. **Family generation parameters** — each family's `build()` lambda picks numbers that make its
   intended arithmetic work out (e.g. `mean_of_three` samples three values whose sum divides by 3).
2. **`evaluate_plan_v2`** — a from-scratch Python DAG walker (Kahn's-algorithm toposort + per-op
   switch) living inside `m22_dataset.py` itself, written independently of any family's own math,
   that interprets the generic `nodes`/`resultNode` plan shape the same way `plan-verifier.ts`'s
   evaluator does but in a separate implementation and language.
3. **The real TypeScript executor** — `m22_ts_verify_dataset.ts` loads every row from the committed
   `.jsonl` files and runs it through the actual production pipeline: `verifyPlanV2()` →
   `buildPlanV2Program()` → `executeValidatedProgram()` with the real M2.2 tool registry — i.e. the
   exact code path MathBrainV2 inference will execute at runtime.

`generate_row()` **drops** (never silently "fixes") a row whenever: the family/template slot
mapping is inconsistent, the Python DAG evaluator raises (cycle, div-by-zero, etc.), or an
`"integer"`-typed family produces a non-integer result instance.

Stage 3 was run over the full, final dataset after generation:

```
train.jsonl:        11970/11970 agree (100.00%), 0 mismatches
validation.jsonl:    1520/1520  agree (100.00%), 0 mismatches
independent.jsonl:   1520/1520  agree (100.00%), 0 mismatches
```

Per-split summaries are saved at `training/nla/m22/data/{train,validation,independent}.ts-verified.json`.

## 4. Final row counts

Generated with `python3 m22_dataset.py --train-per-family 630 --validation-per-family 80
--independent-per-family 80 --seed 2022`:

| Split | Rows | EN | ZH | Distractor rows (YEAR span) |
|---|---|---|---|---|
| train | 11,970 | 5,985 | 5,985 | 3,689 (30.82%) |
| validation | 1,520 | 760 | 760 | 470 (30.92%) |
| independent | 1,520 | 760 | 760 | ~470 (~30.9%) |
| **Total** | **15,010** | | | |

19 families × 630/80/80 per split, exactly even — 19 × (630+80+80) = 15,010, no shortfall. This
clears the mission's "≥10,000 validated word problems" requirement with headroom
(15,010 total, 11,970 of which are train). Per-file SHA-256 hashes and full per-family/per-language
breakdowns are recorded in `training/nla/m22/data/dataset-manifest.json`.

Generation attempted `attempts < target * 6` per family/split before giving up; actual drops during
the final run were 65 out of ~15,075 attempts (~0.43%), all comfortably inside that budget, so no
family fell short of its target.

## 5. Manual audit and real bugs found/fixed during this milestone

A deterministic random sample of 220 rows (`random.Random(777)`, drawn across all three splits and
all 19 families) was read in full by hand. This surfaced two categories of real, fixed issues:

**A. Generator-correctness bugs (silently dropped entire families before the fix):**

- The original slot-remapping logic in `generate_row()` *asserted* that every family's `_lit(i)`
  declaration order matched its templates' `<NUM:key>` appearance order, rather than deriving the
  mapping dynamically. Two families (`simple_probability`, `ratio_share`) had templates listing
  their quantities in a different order than their `build()` functions declared the matching
  literal nodes, so 100% of both families' rows were being dropped. **Fix:** remap each row's
  `numberSlot` dynamically from the literal KEY's position in that specific rendered template,
  rather than require a hand-maintained global ordering convention to hold for every family/template
  pairing.
- Attempt-counter-based EN/ZH alternation (`language = "en" if (produced + attempts) % 2 == 0 else
  "zh"`) skewed a test run to 89 ZH rows vs 1 EN row once one language's attempts were failing more
  than the other's. **Fix:** alternate on the `produced` (success) counter instead of the `attempts`
  counter.
- A stray literal English word `"water"` was embedded inside an otherwise-Chinese
  `fraction_of_base` validation template ("...现在装了<NUM:num>/<NUM:den>。water箱里有多少升水?").
  **Fix:** corrected to `水箱`.

**B. Pedagogical-quality issues (mathematically correct, but poor example problems) — found by the
220-row manual audit, not by either automated verification stage, since both agreed on the
(correct) arithmetic regardless:**

- `mean_of_three` could produce "test scores" above 100 (e.g. "scored 138 in three tests") because
  values were sampled around a chosen mean with a wide ±50 spread. **Fix:** rewrote
  `_mean_of_three_values()` to sample all three values directly in `[1, 100]` and retry until their
  sum divides by 3 evenly, so every value stays in a score-plausible range.
- `hcf_two`/`lcm_two` could sample `a == b` (e.g. "lowest common multiple of 3 and 3"),
  mathematically well-defined but a trivial, non-illustrative example. **Fix:** added
  `_distinct_pair_values()`, shared by both families, which rejects `a == b`.
- `ratio_share` could sample a ratio not in lowest terms (e.g. "in the ratio 2:2"). **Fix:**
  `_ratio_share_values()` now rejects pairs with `gcd(a, b) > 1`.

After all four generator fixes, the dataset was regenerated from scratch and both the full
exhaustive stage-3 TypeScript check (100% agreement, above) and a second independent 250-row manual
audit sample (`random.Random(42)`) were re-run; the second audit found **zero** remaining issues of
either kind.

## 6. Tests

`tests/nla-m22-dataset.test.ts` (new, 5/5 passing):

1. All three split files exist and total ≥ 10,000 rows.
2. No train/validation/independent wording leakage, per family, across the full generated dataset.
3. A deterministic sample (every 37th row) from each split round-trips through the real
   `verifyPlanV2` → `buildPlanV2Program` → `executeValidatedProgram` pipeline and matches
   `goldAnswer` exactly (this is the same check `m22_ts_verify_dataset.ts` runs exhaustively over
   100% of rows; this test keeps a fast subset in the normal `tsx --test` regression run).
4. Distractor YEAR spans are present, correctly offset, and never referenced by a plan's literal
   `numberSlot`.
5. `dataset-manifest.json`'s recorded row counts match the actual committed files.

Full regression after this milestone: `npx tsc --noEmit` clean;
`npx tsx --test tests/nla-*.test.ts tests/gen2*.test.ts tests/local-preview-runs.test.ts` →
**144 tests, 143 pass, 1 skip (pre-existing baseline skip), 0 fail**.

## 7. Known limitations / deliberately out of scope for M3

- Distractor injection is YEAR-only (a trailing parenthetical date), matching M1's `YEAR` token
  type; no other distractor kinds (e.g. irrelevant extra quantities inline in the sentence) are
  generated yet.
- `ratio_share`'s "first share" wording only asks for the first ratio term's share, never the
  second share or the difference between shares — a narrower exercise of `fractionOf`/`add`
  composition than the op pair could support.
- The dataset's English and Chinese name pools and vocabulary are hand-written and modest in size
  (see `NAMES_EN`/`NAMES_ZH` in the generator); this bounds surface diversity within each split but
  does not affect the leakage-prevention property, which is enforced at the template level.

## 8. Files touched/added this milestone

- `training/nla/m22/scripts/m22_dataset.py` — generator (authored previous turn, fixed and run this turn).
- `training/nla/m22/scripts/m22_ts_verify_dataset.ts` — new, stage-3 independent TypeScript verifier.
- `training/nla/m22/data/{train,validation,independent}.jsonl` — new, generated output.
- `training/nla/m22/data/dataset-manifest.json` — new, per-split integrity/family/language/hash summary.
- `training/nla/m22/data/{train,validation,independent}.ts-verified.json` — new, stage-3 verification run output.
- `tests/nla-m22-dataset.test.ts` — new, 5 tests.
- `reports/m22/M3-dataset-report.md` — this report.
