# M15.1 Past-Paper, Marking-Scheme & Open Problem-Solving Sources Audit

**Retrieval Date:** 2026-11-28 (UTC)
**Scope & Legal Compliance:** Only publicly accessible repositories with explicit open-source licenses (`MIT`, `Apache-2.0`) were inspected via GitHub REST API (`api.github.com`). No proprietary exam-board answer keys or large copyrighted exam passages were reproduced or copied. Only transferable **problem-solving schemas, step-level marking rubrics, error-pinpointing criteria, and verification methods** were extracted and used to author **100% original** training items in our Answer-Method Corpus (`m15_1_answer_method_corpus.jsonl`), which is strictly audited for zero overlap against `m15_1_unseen_200q.jsonl`.

---

## 1. Inspected Sources & Licensing Metadata

| # | Repository | URL | Owner | License | Inspected Commit | Usage / What Was Extracted |
|---|---|---|---|---|---|---|
| 1 | `peter-coulson/paperlab-public` | https://github.com/peter-coulson/paperlab-public | `peter-coulson` | MIT | `c3d147a3ca5c` | Marking-pipeline rubric structure (`M1` Method Mark, `A1` Accuracy Mark dependent on `M1`, `B1` Independent Mark, `FT` Follow-Through, `oe` Or Equivalent, `cao` Correct Answer Only). Proprietary sample paper markdowns were **not** copied. |
| 2 | `openai/prm800k` | https://github.com/openai/prm800k | `openai` | MIT | `7ecc794703b2` | Step-level process supervision schema (stepwise correctness labeling `{+1, 0, -1}`, locating the first erroneous reasoning step, symbolic equivalence grading in `grader.py`). |
| 3 | `openai/grade-school-math` | https://github.com/openai/grade-school-math | `openai` | MIT | `3101c7d50724` | Multi-step word-problem decomposition & intermediate calculator annotation pattern (`<<expr=val>>` -> `<res_k>` chaining). |
| 4 | `arkilpatel/SVAMP` | https://github.com/arkilpatel/SVAMP | `arkilpatel` | MIT | `78e727689e1c` | Structural & linguistic adversarial perturbations (distractor entities, reversed relational phrasing, target-entity shifts). |
| 5 | `hendrycks/math` | https://github.com/hendrycks/math | `hendrycks` | MIT | `985bdc1696e8` | Worked-solution structuring across algebra, counting/probability, and number-theory subskills. |
| 6 | `google-deepmind/mathematics_dataset` | https://github.com/google-deepmind/mathematics_dataset | `google-deepmind` | Apache-2.0 | `427f45075f84` | Modular skill taxonomy (`arithmetic`, `algebra`, `comparison`, `measurement`, `numbers`, `probability`) and unit/comparison formulation. |
| 7 | `huggingface/Math-Verify` | https://github.com/huggingface/Math-Verify | `huggingface` | Apache-2.0 | `ba3d3aaff23b` | Canonical equivalence verification principles (fractional/decimal/percentage equivalence, sign & unit normalization). |
| 8 | `LYH-YF/MWPToolkit` | https://github.com/LYH-YF/MWPToolkit | `LYH-YF` | MIT | `0993beb336c2` | Bilingual / Chinese math word-problem operator-tree framing and equation-template diversity concepts. |

---

## 2. Transferable Marking-Scheme & Reasoning Principles Applied to M15.1

1. **Method-Before-Accuracy Separation (`M1 -> A1`, inspired by `paperlab-public`):**
   - A valid final number is only trustworthy if the *method* (`M1`: operator choice, operand slot binding, distractor exclusion, unit alignment) matches the question's actual ask.
   - M15.1's `[review]` stage explicitly checks whether `[think]` satisfied the method criteria before either emitting `[review] retain [/review]` or `[review] revise ... [/review]`.
2. **Step-Level Error Pinpointing (inspired by `openai/prm800k`):**
   - When an initial trace fails or execution returns an error/implausible result, the model learns to pinpoint the *faulty step or slot* (e.g., wrong divisor `0`, unexcluded distractor, wrong sign, missing unit conversion, stale Working Memory value) rather than blindly regenerating the same trace.
3. **Follow-Through & Consistency Verification (inspired by `FT` / `oe` / `Math-Verify`):**
   - Post-execution checks verify unit consistency, sign/bound sanity (e.g., probability $\in [0, 1]$, remaining count $\ge 0$, discounted price $<$ original price unless markup), and reverse-operation invariants (`quotient * divisor == dividend`, `part1 + part2 == total`).
4. **Linguistic Perturbation & Target-Shift Defense (inspired by `SVAMP`):**
   - Original training scenarios pair contrasting phrasings ("kept vs given away", "not discounted, marked up", "A has X more than B" vs "B has X more than A", "ask for remainder vs ask for total") to prevent shallow keyword-to-operator shortcuts.
5. **Anti-Curriculum-Overfitting Safeguards:**
   - All items in `m15_1_answer_method_corpus.jsonl` are freshly authored in M15.1's slot-grounded / bilingual format, never drawn from `m15_1_unseen_200q.jsonl`, and explicitly audited against the 200Q frozen test set and all historical test sets (`Unseen 60Q`, `M15 40Q`, `205Q`, `Phase5 60Q`, `Pract8Q`).
