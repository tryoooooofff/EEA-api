# Stage 5 Part VI — Pro-Readiness Gate Verdict

**Status: Gate NOT MET.** 1 of 6 criteria fully met, 3 partially met, 2 not met. Materially more
evidence-grounded than Stage 4's assessment (gradient diagnostics now exist, A+ now exists and is
gradient-verified bidirectional, the retry gap is substantially closed), but the gate's bar — reliable,
reproducible, multi-seed, zero-family-elimination quality — is not yet cleared.

## 1. Criterion-by-criterion verdict

| # | Criterion | Verdict | Evidence |
|---|---|---|---|
| 1 | State & multi-output completeness preserved across turns via Shared Working Memory | **Partially met** | The Goal Manager + (for A+) Shared Working Memory correctly track per-output status across the full episode — confirmed structurally (`GoalManager.snapshot()`) and via the 100% oracle pass. But *empirically*, `output_count_match_rate` (whether the model predicts the right *number* of outputs at all) ranges 0.632–0.873 across architectures/seeds on the Frozen Acceptance Test (`stage5-13family-acceptance-report.md` §4) — representable and mechanically correct, not yet reliably achieved by the trained models. |
| 2 | Closed-loop unified advantage: ≥1 of A+/B+/C+ reproducibly beats A on **both** Frozen Acceptance **and** Natural Expression Benchmark, all 3 seeds | **Not met** | `stage5-arch-aplus-and-ablation-study.md` §3: no candidate passes all 6 (3 seeds × 2 benchmarks) checks. A+ is the closest (wins/ties 2 of 3 Acceptance seeds, highest Acceptance mean+floor) but loses the Natural Benchmark comparison on 2 of 3 seeds. |
| 3 | Zero-family-elimination: all 13 families achieve solid non-zero free-running EM | **Not met** | `stage5-13family-acceptance-report.md` §2: only 5 of 13 families are reliably non-zero (for some architecture, across all 3 seeds); 8 families hit exact 0.000 for every architecture on at least one seed. |
| 4 | `single-step`/`ambiguous` regressions resolved | **Partially met** | `stage5-retry-and-regression-fixes.md` §4: `single_step_zh` clearly improved and consistent; `ambiguous` improved on 2/3 seeds but still hits 0.000 on one; `single_step_en` shows a new, modest regression introduced by this stage's own oversampling change. |
| 5 | Natural language generalization demonstrated by the winning architecture | **Not met** | No winning architecture exists (criterion 2). Taking the best default (A): generalizes on 5/7 Natural Expression Benchmark categories but fails completely and reproducibly on 2/7 (`ambiguous_requiring_clarification` 0.000 everywhere; `multi_answer_single_sentence` strict completeness 0.000 everywhere) — `stage5-natural-expression-benchmark.md` §3-4. |
| 6 | Reproducibility: 100% deterministic oracle pass on ALL splits, 100% pass on `s4_tests.py` + `s5_tests.py` | **Met** | Oracle: 100% exact match on `train` (5,330/5,330), `s5_dev` (719/719), `s5_acceptance` (649/649), and (from Stage 4, unchanged/still valid) all 4 Stage 4 splits. Tests: `s4_tests.py` 8/8 PASS, `s5_tests.py` 15/15 PASS (re-verified this stage, after the full retrain and all evaluation runs, with no regressions). |

## 2. What this stage demonstrably fixed, with evidence (do not understate real progress)

1. **The `classify_error`/retryable root-cause bug is fixed and verified at the feature level**
   (`stage5-retry-and-regression-fixes.md` §1) — the single specific defect Stage 4 left as an
   "explicitly open gap."
2. **`tool_failure_recovery_retry` moved from Stage 4's 0.000–0.210 ceiling to 0.455–1.000 on 3 of 4
   architectures** on the Frozen Acceptance Test (§3 of the same report) — a decisive, reproducible
   improvement for that specific, previously-named gap (though not for C+, and not yet shown to
   generalize off-distribution, §3a of the same report).
3. **Architecture A+ exists, is matched-budget (299,516 params, within the ~300K envelope), and its
   closed-loop bidirectional coupling is gradient-verified, not just claimed** — `norm_g_parse>0` AND
   `norm_g_exec>0` at its Shared Working Memory in every epoch of every seed
   (`stage5-gradient-and-understand-diagnostics.md` §2,7), in direct, measured contrast to Architecture
   A's structurally one-way handoff (`norm_g_exec=0.0` exactly, every epoch, every seed).
4. **The root cause of Stage 4's unverified A>B>C ranking is now measured, not assumed**: B+/C+ suffer
   severe, consistently worsening destructive gradient conflict (cos θ reaching -0.93 to -0.99 by the
   final epoch across shared groups and all 3 seeds) while A+ shows only weak, sign-oscillating,
   non-worsening conflict — directly explaining, with evidence, why shared-backbone architectures
   underperform and pointing to a specific, scoped fix (PCGrad/adapters) that was NOT yet implemented
   (§3 below explains why).

## 3. New issues this stage surfaced (own honestly — Part VII's "failure-driven science" standard)

- **`tool_failure_recovery` (give-up variant) regressed to near-total failure** (0.000 on 11 of 12
  architecture×seed combinations on the Frozen Acceptance Test, vs. Stage 4's 0.162–0.457) — most
  plausibly a side effect of this stage's own retry-family oversampling crowding out its sibling family
  (`stage5-13family-acceptance-report.md` §3). This is a **new regression**, not previously present,
  and must be fixed before any re-attempt at this gate.
- **`single_step_en` shows a new, modest regression** (`stage5-retry-and-regression-fixes.md` §4) from
  the same oversampling interaction.
- **`ambiguous_requiring_clarification` (the Natural Expression Benchmark category, distinct from the
  `ambiguous` family) fails totally and reproducibly for every architecture and seed** — a clean,
  structural gap in the model's ability to recognize underspecified-intent requests, as opposed to
  missing-data requests (which it handles well: `insufficient_info_abstain` scores 1.000 per-output
  accuracy everywhere).
- **8 of 13 acceptance families remain unreliable** (hit exact 0.000 for every architecture on at least
  one seed), a broader set than Stage 4 had flagged, including several (`multi_output_pair`,
  `multi_output_stats`, `multi_question`, `mixed_language`) not previously called out as at-risk.

## 4. Fix-selection decisions NOT yet implemented, with explicit rationale (Part II/VII requirement)

- **PCGrad / adapters / gradient isolation for B+/C+**: per Part II's rule, this is the correct response
  to the confirmed destructive conflict (§2 item 4 above). **Decision: not implemented this stage**,
  because B+/C+ did not win the empirical ablation regardless of their gradient pathology — investing
  engineering time to rescue architectures that are not leading contenders is not justified until a
  future iteration specifically needs their shared-backbone parameter-efficiency tradeoff. This decision
  is explicit and reversible, not an oversight.
- **Per-family-independent oversampling weights**: the single most likely fix for both new regressions
  in §3 (currently `single_step_en/zh`, `ambiguous`, and `tool_failure_recovery_retry` all share one
  rebalancing pass and compete for the same budget). Scoped but not implemented this stage due to time.
- **A dedicated `ambiguous_requiring_clarification`-style contrastive training signal**: the Natural
  Expression Benchmark category failure (§3) has no corresponding training-time analog at all currently
  — `s5_dataset.py`'s `ambiguous` family tests a different (template-level) kind of ambiguity. Adding a
  natural-phrasing contrastive family for this specific signature is the most direct fix and is deferred
  to Stage 6 prep.

## 5. Stage 6 prep (Part VI item 10)

Per §2/§3/§4 above, this stage does **not** force a single architecture choice for Stage 6:

- **If Stage 6 must proceed now**, Architecture A remains the defensible default: best Dev Validation
  mean (0.501), best Natural Expression Benchmark mean (0.357 per-output accuracy), simplest/cheapest
  to train (no auxiliary parse-verify loss term, no shared-memory coupling to tune), and its one
  structural weakness (zero gradient coupling, hence no closed-loop clarification capability) is a known,
  explicit, documented tradeoff rather than an unverified assumption.
- **A+ is the leading alternative candidate**, not yet confirmed: its Frozen Acceptance advantage
  (highest mean 0.523, highest floor 0.502) is real and reproducible on that specific benchmark, but the
  evidence base (3 seeds) is underpowered to fully confirm it, and it does not yet carry over to natural
  phrasing. **Recommendation**: before committing Pro-scale compute to A+, re-run the A-vs-A+ Frozen
  Acceptance comparison with 10 seeds (cheap at this model scale) specifically to either confirm or
  reject the signal found here.
- **Do not build Stage 6 around B+ or C+** without first applying the PCGrad/adapter fix from §4 and
  re-measuring — their current destructive-conflict-saturated numbers likely understate what they could
  achieve and are not a fair basis for exclusion OR inclusion as-is.
- **Pro memory/params/throughput**: all four Stage 5 architectures are ~300K-parameter toy-scale models
  running on CPU; none of the measured training times (6–150s/epoch depending on architecture) or
  per-episode rollout costs (sub-second) present any throughput concern at Pro scale — the blocking
  factors for Stage 6 are entirely the accuracy/reliability gaps in §§2-3, not compute.
- **Deterministic Stage 6 launch config**: carry forward `s5_trainer.py`'s CLI shape
  (`--epochs --archs --seeds --batch-size --ckpt-prefix`) unchanged; the next concrete launch should use
  the fixes from §4 item 2 (independent oversampling weights) as its first and cheapest experiment,
  before any architecture-level change.

## 6. Overall recommendation

**Do not declare the Pro-Readiness Gate met.** This stage closed one explicitly-named Stage 4 gap
decisively (`tool_failure_recovery_retry`) and produced the first rigorous, evidence-based diagnosis of
the A>B>C gradient question Stage 4 could only speculate about — real, substantive progress. But it also
surfaced a broader-than-expected zero-family-elimination gap (8/13, not the smaller set Stage 4
implied), one clean new regression (`tool_failure_recovery` give-up variant), and a clear natural-
language generalization gap (2/7 Natural Expression Benchmark categories fail totally). The correctly-
ordered next step, consistent with Part VII's staged-gate discipline, is: fix §3's two regressions with
independent oversampling weights (cheap, no architecture change), re-run the A-vs-A+ comparison with
more seeds, and only then re-attempt this gate — not proceed to Stage 6's full Pro training run on the
current evidence.
