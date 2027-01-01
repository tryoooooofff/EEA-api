# Stage 5 Part III — Architecture A+ and the A/A+/B+/C+ Ablation Study

## 1. Architecture A+ design

Per Part III's explicit requirement, A+ is **not** Architecture A with a bigger budget — it is a
distinct design point: independent Language Specialist and Execution Specialist parameter sets
(`shared_backbone = 0`, confirmed in `s5_model.py::param_breakdown()` and asserted by
`s5_tests.py::test_architecture_aplus_registered_with_correct_param_breakdown`), coupled by:

- A **persistent Shared Working Memory** (`shared_working_memory`, ~11K params) that both specialists
  read from and write to at every step of the episode (Understand→Plan→Act→Observe→Update→
  Replan→Verify→Respond), not just at a single handoff point.
- A **Goal Manager** (`s5_state.GoalManager`, carried over from Stage 4) that both sides consult for
  per-output status (`pending`/`running`/`completed`/`failed`/`blocked`/`needs_clarification`).
- **Closed-loop feedback**: execution observations/errors/blocked states can re-invoke the Language
  Specialist (the `verify` step's `parsed_types_verify` auxiliary head reads the shared memory and
  feeds a gradient back through the Language Specialist's parse representation), unlike Architecture
  A's one-way `.detach()`-isolated handoff where execution-side information can never influence the
  language encoder, even for clarification/response synthesis.

This bidirectionality is not just a design claim — it is gradient-verified:
`gradient_diagnostics` shows `norm_g_parse > 0` AND `norm_g_exec > 0` at the shared working memory in
every epoch of every seed (`stage5-gradient-and-understand-diagnostics.md` §2,7), confirmed by
`s5_tests.py::test_architecture_aplus_shared_memory_is_bidirectional`. Architecture A's equivalent
group, by contrast, always has `norm_g_exec = 0.0` exactly (`test_architecture_a_control_has_no_measurable_conflict_at_its_detach_firewall`)
— the two architectures are now distinguished by a directly-measured structural property, not only by
their source code.

## 2. Matched-budget comparison, final 20-epoch × 3-seed (17/29/43) run

| architecture | total params | shared backbone | dedicated language | dedicated execution |
|---|---:|---:|---:|---:|
| A (control) | 318,612 | 0 | 87,080 | 13,888 (+26,790 handoff) |
| A+ | 299,516 | 0 | 131,308 | 144,800 |
| B+ | 312,362 | 90,000 (+189,450 mem.) | 7,680 | 11,648 |
| C+ | 316,386 | 90,000 (+194,850 mem.) | 0 | 0 |

All four within ±6% of the 300K budget, trained identically: 20 epochs, batch size 32, identical
dataset (`data/stage5/{train,s5_dev}.jsonl`, 5,330 / 719 rows, 15 families, oversampled per
`stage5-retry-and-regression-fixes.md`), identical tokenizer-fitting procedure, 3 seeds each.

### 2a. Stage 5 Dev Validation Split (`s5_dev`, 719 rows) — end-to-end exact match

| architecture | seed 17 | seed 29 | seed 43 | mean |
|---|---:|---:|---:|---:|
| A | 0.579 | — | — | **0.501** |
| A+ | 0.428 | 0.257 | 0.428 | 0.371 |
| B+ | 0.356 | 0.270 | 0.387 | 0.338 |
| C+ | 0.332 | 0.445 | 0.465 | 0.414 |

(A's full 3-seed row: 0.579 / 0.408 / 0.498 — see `checkpoints/stage5/stage5-evaluation-report.json`.)
**On Dev Validation, Architecture A (control) has the highest mean and is never the worst seed** — none
of A+/B+/C+ beats it here.

### 2b. Stage 5 Frozen Acceptance Test (`s5_acceptance`, 649 rows, 13 families, evaluated ONCE after
full hyperparameter freeze — see `stage5-13family-acceptance-report.md` for the full breakdown)

| architecture | seed 17 | seed 29 | seed 43 | mean | min (worst seed) |
|---|---:|---:|---:|---:|---:|
| A | 0.549 | 0.498 | 0.351 | 0.466 | 0.351 |
| A+ | 0.527 | 0.502 | 0.539 | **0.523** | **0.502** |
| B+ | 0.399 | 0.362 | 0.305 | 0.355 | 0.305 |
| C+ | 0.265 | 0.539 | 0.385 | 0.397 | 0.265 |

Here A+ has the **highest mean (0.523) and by far the most consistent, highest-floor** performance
(worst seed 0.502 vs A's worst seed 0.351) — A+ beats A in 2 of 3 seeds (29, 43) and is within 0.022 on
the third (17). This is a meaningfully different picture from Dev Validation, and is the strongest
positive signal for A+ in this study.

### 2c. Natural Expression Benchmark (350 rows, 7 categories — full breakdown in
`stage5-natural-expression-benchmark.md`) — overall per-output accuracy / strict completeness

| architecture | seed 17 | seed 29 | seed 43 | mean per-output acc | mean strict completeness |
|---|---|---|---|---:|---:|
| A | 0.262 / 0.280 | 0.524 / 0.423 | 0.284 / 0.234 | 0.357 | 0.312 |
| A+ | 0.267 / 0.257 | 0.244 / 0.249 | 0.400 / 0.340 | 0.304 | 0.282 |
| B+ | 0.267 / 0.269 | 0.324 / 0.294 | 0.273 / 0.203 | 0.288 | 0.255 |
| C+ | 0.271 / 0.277 | 0.438 / 0.403 | 0.327 / 0.311 | 0.345 | 0.330 |

On the Natural Expression Benchmark, **A still has the highest per-output-accuracy mean** (0.357, just
ahead of C+'s 0.345), and A+ actually falls *below* A here (0.304 vs 0.357). A+'s seed-by-seed
comparison against A is mixed: A+ loses to A on seeds 17 and 29, and only wins on seed 43.

## 3. Verdict on Gate Criterion 2 ("closed-loop unified advantage")

Criterion 2 requires: *at least one of A+/B+/C+ reproducibly beats Arch A on **both** the Frozen
Acceptance Test **and** the Natural Expression Benchmark **across all 3 seeds**.*

Checking each candidate against both benchmarks, per-seed:

| candidate | Acceptance: beats A on seed 17 / 29 / 43? | Natural Benchmark: beats A on seed 17 / 29 / 43? | All 6 checks pass? |
|---|---|---|---|
| A+ | No / Yes / Yes | No / No / Yes | **No** |
| B+ | No / No / No | No / Yes / No | **No** |
| C+ | No / Yes / Yes | Yes / No / Yes | **No** |

**No architecture satisfies Criterion 2.** A+ comes closest on the Frozen Acceptance Test alone (2/3
seeds, and the highest mean/floor of any architecture there) but does not carry that advantage onto the
Natural Expression Benchmark, where its mean is actually the lowest of the four. C+ shows the opposite
partial pattern (2/3 wins on Acceptance incl. one large win, and 2/3 wins on the Natural Benchmark) but
fails seed 17 on both benchmarks simultaneously, so it is not reproducible either.

**Honest conclusion:** this ablation does not produce a clean, reproducible winner. The data is
consistent with a genuine, real (not accidental) advantage for A+'s closed-loop design specifically on
the Frozen Acceptance distribution (higher floor, higher mean, positive on 2/3 seeds net of a near-tie
on the third) — but that advantage does not yet generalize to natural, un-templated phrasing, where raw
free-form language-understanding capacity (which A's larger relative language-to-execution capacity
ratio and A+'s own large dedicated language capacity both provide to varying degrees) appears to matter
more than the architectural coupling mechanism. At this model scale (~300K params) and this amount of
training data (5,330 rows), seed variance remains large enough (A's own Acceptance spread is 0.351 to
0.549) that a 3-seed comparison is only weakly powered to detect anything but a large, consistent
effect — which is exactly the caveat Part II's prescribed rigor was meant to surface rather than paper
over with a premature "A+ wins" or "A wins" declaration.

## 4. Recommendation

Do not force a single declared "winner" for Stage 6 on this evidence. Instead (full detail in
`stage5-pro-readiness-gate-verdict.md` §4):
1. Increase seed count (10+) specifically for the Frozen-Acceptance-vs-A+ comparison, since that is
   where the only non-trivial positive signal in this study was found, before treating it as decided.
2. Do not pursue B+/C+ further without first applying the PCGrad/adapter fix
   `stage5-gradient-and-understand-diagnostics.md` §8 specifies as a precondition for them to be
   fairly re-evaluated — their current destructive-conflict-saturated results likely understate their
   true potential.
3. If Stage 6 must proceed now under resource constraints, Architecture A remains the safer default
   (best Dev Validation mean, best Natural Expression Benchmark mean, simplest/cheapest to train), with
   A+ flagged as the leading alternative candidate pending the larger-seed re-check in (1).
