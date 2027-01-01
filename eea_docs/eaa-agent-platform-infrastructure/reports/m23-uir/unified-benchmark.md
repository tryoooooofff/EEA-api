# Unified Benchmark — NLA "M11 Unified Intelligence Research"

> **PATH REDIRECTION NOTICE (restated).** Requested paths `training/nla/m11/` / `reports/m11/` are
> occupied by the unrelated, completed "NLA M1.1" milestone. This is the requested
> `unified-benchmark.md`, produced instead under `reports/m23-uir/`.

**Status: Completed for the 300K pilot scope; explicitly NOT the final frozen real-world benchmark the
directive calls for (see Sec 3).** This is the single end-to-end number the whole program is ultimately
judged on: can ONE system understand a request, plan/execute multi-step tool use, observe real results,
replan, verify every goal is complete, and respond correctly — never inventing missing information.

## 1. The headline number

**End-to-end exact match rate** (free-running, test split, n=420, per `m23_evaluator.score_episode`'s
`exact_match`: every requested output present, in the right position, with the right type/status, and —
for every output the gold trajectory resolves — a numerically correct value):

| Arch | seed 17 | seed 29 | seed 43 | **mean** | stdev |
|---|---:|---:|---:|---:|---:|
| A (Independent) | 0.162 | 0.069 | 0.071 | **0.101** | 0.043 |
| B (Shared+Dual) | 0.174 | 0.055 | 0.100 | **0.110** | 0.049 |
| C (Unified) | 0.202 | 0.131 | 0.081 | **0.138** | 0.050 |

**10–14% of test episodes are answered completely and correctly, end to end, with zero teacher
forcing.** This number should be read against the Stage 1 audit's baseline framing: PlannerV1/V2 score
~1.5/10 (15%) on a DIFFERENT, real-use benchmark that this pilot's synthetic dataset does not replace
(see Sec 3). The pilot numbers are NOT directly comparable to that 1.5/10 figure — they are measured on
a different (synthetic, template-based, pilot-scale) dataset, deliberately easier in some ways
(bounded vocabulary, pre-detected numbers) and deliberately harder in others (explicit multi-output and
chain-dependency families the old baseline never had to attempt at all, since its architecture could not
represent more than one output). The honest comparison is qualitative, not numeric: **none of the three
candidate architectures yet reliably solves the multi-output/multi-step mechanics this program exists
to fix** (Sec 2), even though all three CAN represent it structurally (unlike PlannerV1/V2, which
cannot represent it at all).

## 2. Breakdown of the 86–90% that fails

From `300k-pilot-experiments.md` Finding 3 (best single run, C seed 17):

- Single-output requests: 54–89% correct (EN/ZH) — the system basically works here.
- Multi-output / multi-step-chain requests: at or near 0% correct, even when the LANGUAGE side
  correctly determines how many outputs are wanted and of what type (`300k-failure-analysis.md` Sec 3).
- Ambiguous requests (correct behavior = decline to answer, never fabricate): 0–100% depending on seed
  (1.0 for seed 17 across all 3 architectures, 0.0 for seeds 29/43) — **not yet reliable**, but
  critically, never observed to FABRICATE a value where gold expects `unresolved` (`m23_evaluator.py`'s
  harness enforces this at the tool-call level: it is architecturally impossible for the harness to bind
  a value that did not come from a real tool call).
- Tool-failure recovery: 0% across every architecture/seed — the system does not yet reliably replan
  after an observed tool failure (Sec 4 of `execution-benchmark.md`).

## 3. This is NOT yet "the new frozen real-world benchmark replacing the 1.5/10 baseline"

The directive (Part IX) calls for "a new frozen real-world benchmark replacing the 1.5/10 baseline,
dev/test-disjoint, multi-answer tasks penalized for partial completion." `training/nla/m23-uir/data/`
satisfies the STRUCTURAL requirements of such a benchmark (dev/test-disjoint by construction, partial
multi-output completion scored honestly via `end_to_end_exact_match`'s all-or-nothing criterion per
episode) but is explicitly **synthetic and template-based**, not real-world request data. It is
appropriate and sufficient for the 300K pilot's own judging criterion (structural mechanics — Part VI),
but should not be mistaken for, or substituted for, a genuine frozen real-world benchmark at Pro-model
acceptance time. Building that benchmark (likely by curating or re-annotating real multi-request
interactions, with the SAME dev/test-disjoint and multi-answer-partial-credit discipline this synthetic
set already demonstrates) is in-scope future work, not yet started this session.

## 4. Reproducibility

Every number in this report is reproducible from committed artifacts:
```bash
cd training/nla/m23-uir/scripts
python3 m23_evaluator.py --split test --archs A,B,C --seeds 17,29,43
# -> training/nla/m23-uir/checkpoints/pilot-evaluation-report.json (full per-family breakdown)
```
Checkpoints (`pilot-{A,B,C}-seed{17,29,43}.pt`) are self-describing (saved vocab, config, full training
history) — this evaluation can be re-run against them, or against newly retrained checkpoints, without
any other session state.

## 5. Overall verdict against Part VII's Phase 2 gate (cross-referenced from `300k-pilot-experiments.md` Sec 7)

**Not met.** Multi-output state preservation is structurally possible but not reliably achieved;
no architecture clearly beats the independent baseline at n=3 seeds; the tool-failure-recovery and
dependency-chaining mechanics are confirmed, reproducible (0% across every run), unresolved gaps. Next
required step per the directive is Stage 4 failure-driven iteration (`300k-failure-analysis.md` Sec 3),
not Phase 2 Pro-model training (`pro-training-design.md` Sec 1).
