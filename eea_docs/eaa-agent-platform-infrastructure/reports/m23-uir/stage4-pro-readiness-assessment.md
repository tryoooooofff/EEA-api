# Stage 4 Pro-Readiness Reassessment — NLA M23-UIR

**Status: Blocked (gate not yet met) — but materially closer than Stage 3's assessment.**

## 1. Gate criteria

Part VII's quoted gate criteria (cited verbatim in `300k-pilot-experiments.md` §7: "state preserves all
outputs," "≥1 integrated arch beats independent-module baseline on fresh data," "no critical defects",
"among other things") are expanded here into the 7-point checklist this program has been assessed
against since Stage 3, incorporating the additional gap areas the Stage 4 directive specifically
required be investigated before any re-assessment:

1. Multi-output state is reliably preserved end-to-end (not just representable in schema).
2. At least one integrated architecture clearly beats the independent-module baseline on fresh
   (held-out) data, beyond seed-to-seed noise.
3. No critical defects (silent fabrication, or infrastructure bugs that make a task family
   structurally unscoreable regardless of model quality).
4. The teacher-forced/free-running gap is understood (root cause identified), not just measured.
5. Multi-step tool-chain mechanics work reliably across chain lengths.
6. Tool-failure recovery (both give-up and retry-then-succeed shapes) works reliably.
7. Benchmark results hold up on a frozen, previously-unseen acceptance split (not just
   validation/test, which could in principle have been iterated against).

## 2. Status against each criterion, Stage 3 → Stage 4

| # | Criterion | Stage 3 (pilot) | Stage 4 (this report) |
|---|---|---|---|
| 1 | Multi-output state preserved end-to-end | **Not met** — schema supported it, but 8 of 12 families scored 0.000, meaning outputs were essentially never correctly resolved in practice | **Partially met** — output-count match now 65–92% (test, by architecture), and 7 of 8 previously-0.000 families score 0.26–0.84 mean exact match. Still well short of "reliable." |
| 2 | ≥1 architecture clearly beats baseline on fresh data | **Not met** — pilot called this Inconclusive (A/B/C within noise of each other) | **Partially met** — A now clearly leads (0.555 vs. B 0.412, C 0.366 on test; A's worst seed beats B's best seed) — a resolved ranking, though still only 3 seeds and still well below what "Pro-ready" should mean in absolute terms |
| 3 | No critical defects | **Not met** — the pilot's own two documented bugs were found, but this stage's deeper tracing found the pilot's evaluator had **3 more** structural bugs (B, C, plus the oracle-only #4) that made most families unscoreable by construction, not by model weakness | **Met for the known bug set** — all 4 confirmed bugs fixed; infrastructure proven self-consistent by a 100%-exact-match deterministic oracle across all 4,745 rows in all 4 splits (`stage4-root-cause-analysis.md`). This is a *necessary*, not *sufficient*, condition — it only guarantees no currently-known critical defect, not the absence of any defect. |
| 4 | Teacher-forced/free-running gap understood | **Not met** — pilot measured an 89–100%→24–26% gap but did not isolate its cause | **Met** — isolated via per-head teacher-forced train-vs-test comparison to the `parsed_types` (understand/parse) head specifically (1.000→0.39–0.70), while all mechanical heads hold at 93–100% test accuracy (`stage4-free-running-training.md` §3). Root cause identified; **fix not yet applied** (would require parse-step-focused data/model work, scoped as future follow-up, not implemented this stage). |
| 5 | Multi-step chain mechanics reliable | **Not met** — `two/three/four_step_chain`, `dependent_two_output` all 0.000 | **Partially met** — `two_step_chain` 0.28–0.81, `three_step_chain` 0.20–1.00, `four_step_chain` 0.26–0.80, `dependent_two_output` 0.58–0.84 (by architecture). Large variance across architectures (e.g. `three_step_chain`: A=1.000 but B=0.200) means this is not yet uniformly reliable. |
| 6 | Tool-failure recovery reliable | **Not met** — the one failure family scored 0.000 | **Partially met** for give-up recovery (0.162–0.457), **Not met** for retry-then-succeed recovery (0.000–0.210, `stage4-tool-failure-recovery.md` §3 — an explicitly open gap) |
| 7 | Holds on a frozen acceptance split | **Not assessed this way in the pilot** (pilot used only train/val/test, no separately-frozen acceptance split) | **Met** — acceptance-split results (A 0.546, B 0.394, C 0.354) track test-split results (A 0.555, B 0.412, C 0.366) within 1–2 points for every architecture, evaluated exactly once after training/checkpoint selection were frozen |

## 3. Conclusion

**The Pro-readiness gate remains NOT MET.** Of the 7 criteria: 2 are now fully **Met** (#3 for the known
bug set, #7), 1 is **Met** in the sense of root-cause understanding but not yet remediated (#4), and 4
remain only **Partially met** (#1, #2, #5, #6) — real, measured, substantial progress from Stage 3's "not
met" across the board, but none of the partially-met criteria would support a claim of "reliable" at
production-grade confidence. In particular, criterion #2's resolved architecture ranking (A leads) is
based on only 3 seeds, and `tool_failure_recovery_retry` (#6) is a confirmed, unresolved failure mode
with a specific best-performing architecture (A) scoring exactly 0.000.

**Recommendation, consistent with Part VII's staged-gate discipline:** do not proceed to Phase 2 (Pro
Model) training. The correctly-ordered next steps are: (a) close the `tool_failure_recovery_retry` gap
(§6, `stage4-tool-failure-recovery.md` §3's two ranked hypotheses), (b) run the understand/parse-step
remediation that criterion #4's root cause points to (more wording diversity and/or a stronger text
encoder — `stage4-free-running-training.md` §4's Experiment-D-adjacent follow-up), (c) re-run the
architecture comparison with more seeds (5–10, cheap on this hardware per
`pro-training-design.md` §1) once (a)/(b) are addressed, since the current A>B>C ranking could still
shift once the dominant parse-step bottleneck is reduced. `pro-training-design.md`'s existing
Designed-but-not-implemented Pro architecture design remains valid and does not need revision from this
reassessment, since the primary blocking issues (§2, rows 1/2/5/6) are pilot-scale data/training-process
gaps, not a Pro-architecture design question.
