# Stage 6 Continuation — Priority 1: Multi-Output Integrity Audit

**Status: silent-drop bug CONFIRMED and FIXED. Counts 1-5 now all explicitly supported (1-4 handled
natively; 5+ returns an explicit overflow/unsupported signal, never a silent truncation). Real training
signal added for counts 4 and overflow, which previously had none.**

Reproducible artifact: `training/nla/m23-uir/scripts/s6_multi_output_audit.py`, raw numbers at
`training/nla/m23-uir/checkpoints/stage6/multi-output-audit-results.json`.

## 1. The bug, confirmed

`MAX_OUTPUTS = 4` (inherited from `s5_state.py`) is a **hard architectural cap** — every
architecture's `parsed_types_head` has exactly `MAX_OUTPUTS` output-type slots; there is no way to
literally represent a 5th simultaneous output in the current model. That cap is legitimate. The bug was
in how the Stage 6 Part III dataset generator *reported* exceeding it:

```python
# s6_dataset.py, EpisodeBuilder.parse_step, BEFORE this fix:
padded = (output_types_in_order + ["none"] * MAX_OUTPUTS)[:MAX_OUTPUTS]
...
num_requested_outputs=min(len(output_types_in_order), MAX_OUTPUTS)
```

If ever called with more than 4 requested output types, `num_requested_outputs` was **silently
clipped** to 4 — a genuine 5-output request would be labeled identically to an actual 4-output request,
with nothing anywhere recording that information was dropped. Before this audit, no family actually
triggered this path (every hand-written family request list was ≤3 items — see Section 2), so the bug
was latent, never yet manifested in the shipped dataset, but was live, un-guarded code that the next
family author could trip over silently.

Additionally, before this audit, `num_requested_outputs` **never took the value 4** anywhere in
`train`/`s6_dev`/`s6_acceptance` — the dataset only ever exercised counts {1, 2, 3}, leaving the exact
boundary of the architectural cap completely untested and untrained.

## 2. The fix

1. **`s6_state.py`**: added `NUM_REQUESTED_OUTPUTS_OVERFLOW_CLASS = MAX_OUTPUTS + 1` and widened
   `NUM_REQUESTED_OUTPUTS_CLASSES` from `MAX_OUTPUTS + 1` to `MAX_OUTPUTS + 2` (classes `0..MAX_OUTPUTS`
   plus one dedicated overflow class). This is a Stage-6-only vocabulary extension — `s5_state.py` and
   every Stage 4/5 frozen checkpoint/dataset file are untouched; `s6_model.py`'s `num_outputs_head`
   picks the new size up automatically (it already imported the constant, never hardcoded `5`).
2. **`s6_dataset.py`'s `EpisodeBuilder.parse_step`**: now explicitly checks
   `len(output_types_in_order) > MAX_OUTPUTS` and sets `num_requested_outputs` to the dedicated
   overflow sentinel in that case — **never** silently clips to `MAX_OUTPUTS`. `parsed_output_types`
   still physically stores only the first `MAX_OUTPUTS` types (there is nowhere else to put a 5th), but
   the count head now unambiguously flags that this happened.
3. **Two new families** added to `STAGE6_NEW_ACCEPTANCE_FAMILIES` (present in `train`/`s6_dev`/
   `s6_acceptance`, same 8-template-slot convention as every other Stage 6 family):
   - `fam_four_output_request` — exactly 4 distinct, fully resolvable outputs (sum/difference/
     product/GCD of the same operand pair) — the first real training+eval signal for the AT-the-cap
     boundary.
   - `fam_output_count_overflow` — exactly 5 distinct outputs requested (sum/difference/product/
     quotient/GCD) — **zero** `add_output()` calls, immediate `done` after `parse_step`. The gold
     behavior is to decline the entire request outright rather than silently executing only 4 of 5 and
     reporting success. This is a deliberate design choice: attempting 4-of-5 and declaring completion
     would fabricate a false impression of full completion, which is strictly worse than honestly
     signaling the capability boundary was exceeded.

Family counts: `STAGE6_NEW_ACCEPTANCE_FAMILIES` grew from 5 to 7, `STAGE6_ACCEPTANCE_FAMILIES`
(13+7) from 18 to 20, `FAMILIES` (20+2 contrastive+5 natural) from 25 to 27. `s6_tests.py`'s family-
count assertions were updated accordingly (28/28 passing). All 3 data splits were regenerated from the
updated generator with their documented seeds (0 integrity errors, 0 value mismatches on all 3), and
`s6_acceptance.jsonl`'s hash-lock test re-verified self-consistent against the new generator.

## 3. Section 1 evidence — direct probes at counts 1 through 5

Using the real `EpisodeBuilder.parse_step` code path directly (not a reimplementation):

| requested count | `num_requested_outputs` label | overflow sentinel set? | `parsed_output_types` stored |
|---|---|---|---|
| 1 | 1 | No | `[add, none, none, none]` |
| 2 | 2 | No | `[add, subtract, none, none]` |
| 3 | 3 | No | `[add, subtract, multiply, none]` |
| 4 | 4 | No | `[add, subtract, multiply, gcd]` |
| 5 | **5 (= overflow sentinel)** | **Yes** | `[add, subtract, multiply, gcd]` (first 4 only, as expected — architecture cannot store a 5th) |

Every count 1-5 now produces an explicit, distinguishable, correct label. Count 5 is the first value
that cannot be fully represented structurally, and it is flagged as such rather than silently
relabeled as "4".

## 4. Section 2 evidence — real dataset distribution, post-fix

| split | 1 | 2 | 3 | 4 | overflow (5+) |
|---|---|---|---|---|---|
| train | 6110 | 1560 | 260 | 260 | 260 |
| s6_dev | 824 | 210 | 35 | 35 | 35 |
| s6_acceptance | 614 | 175 | 35 | 35 | 35 |

Counts 4 and overflow now appear in every split, at the same per-family row count as every other new
Stage 6 family (260/35/35), closing the previously-completely-untested boundary.

## 5. Section 3 evidence — real training run, per-count performance (not one aggregate number)

A real Architecture A model trained for 10 epochs on the regenerated real `train.jsonl`, with the
Priority 0 class-weighted loss applied to `num_outputs` as well (weights computed the same
inverse-frequency way: `[0: 1.0, 1: 0.23, 2: 0.903, 3: 5.417, 4: 5.417, overflow: 5.417]`), evaluated
on the regenerated real `s6_dev`:

| count | support | precision | recall | F1 |
|---|---|---|---|---|
| 1 | 824 | 0.902 | 0.814 | 0.856 |
| 2 | 210 | 0.412 | 0.500 | 0.452 |
| 3 | 35 | 0.593 | 1.000 | 0.745 |
| **4 (AT cap)** | 35 | 0.385 | **0.571** | 0.460 |
| **OVERFLOW (>4)** | 35 | 0.586 | **0.486** | 0.531 |

**Overall requested-count accuracy (exact multiclass match): 0.7445** — computed directly from the full
6×6 confusion matrix, not from a binarized or per-family-averaged proxy that could hide a collapsed
class the way Priority 0 found for `ambiguity_status`.

The key finding for this audit: **both previously-untrained classes (4 and overflow) now show
real, above-chance recall** (57.1% and 48.6% respectively, vs. a 16.7% random-guess baseline for 6-way
classification) after just 10 epochs with class weighting — i.e. the architecture and loss function are
capable of learning both the at-cap and over-cap cases once they are actually given labeled training
examples, which they categorically were not before this audit. Class 2 is the weakest absolute
performer (F1=0.452, confused mostly with class 1 and some leakage to class 4 per the raw confusion
matrix) — flagged as a secondary finding for Priority 4's full training run to watch, not something
this audit attempts to fully resolve (10 epochs on one seed is a smoke/validation run, not Priority 4's
full multi-epoch multi-seed training).

## 6. "Never declare complete if outputs dropped" — current status and scope boundary

This audit fixes the **dataset-generation and label layer**: the gold training signal itself no longer
silently clips, and the model now has real supervision for recognizing an overflow request as such.
**Full behavioral verification of the free-running system** (i.e., confirming a deployed model
actually emits/acts on the overflow signal correctly end-to-end, rather than just classifying it
correctly under teacher forcing) is the explicit responsibility of Priority 3's `s6_evaluator.py` and
`stage6-free-running-results.md`, which did not exist before this continuation and are built next —
this report's scope is the integrity of the underlying representation and training data the free-running
evaluator will then exercise.

## 7. Test coverage added this audit

`s6_tests.py` (28/28 passing, zero `s4_tests.py`/`s5_tests.py` regression):
- `test_new_target_vocabs_consistent` updated for the new `NUM_REQUESTED_OUTPUTS_OVERFLOW_CLASS`.
- `test_num_requested_outputs_spans_multiple_values` updated to require counts 1 through `MAX_OUTPUTS`
  AND the overflow sentinel all appear in real generated data (previously only asserted `{1,2,3}`).
- `test_stage6_acceptance_families_is_13_plus_5` / `test_families_dict_is_18_plus_2_plus_5` updated to
  the new family counts (20 acceptance-role, 27 total) — names kept for searchability/history.
