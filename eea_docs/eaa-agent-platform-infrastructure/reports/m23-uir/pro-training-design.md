# Pro Training Design — NLA "M11 Unified Intelligence Research"

> **PATH REDIRECTION NOTICE (restated).** Requested paths `training/nla/m11/` / `reports/m11/` are
> occupied by the unrelated, completed "NLA M1.1" milestone. This is the requested
> `pro-training-design.md`, produced instead under `reports/m23-uir/`. See
> `00-stage0-stage1-audit.md` for the full rationale.

**Status: Designed-but-not-implemented.** Per Part VII, Phase 2 (Pro Model) work only STARTS after the
300K pilot's acceptance gate is met. `300k-pilot-experiments.md` Sec 7 found that gate **not yet met**
(no architecture clearly beats the independent baseline at n=3 seeds; multi-output/chain mechanics gap
open and undiagnosed per `300k-failure-analysis.md` Sec 3). This document is produced anyway, as the
directive requires a design deliverable regardless of pilot outcome, but it is explicitly a DESIGN, not
a started or partial training run — no Pro-scale training has been executed, and none should be, until
the pilot gate closes.

## 1. Pre-conditions before Stage A may start (do not skip)

1. Resolve `300k-failure-analysis.md` Sec 3 (multi-output/chain mechanics gap) through at least one
   full discriminating-experiment cycle, ideally all 3 allowed cycles if the first is inconclusive.
2. Re-run the 300K pilot comparison (more seeds, e.g. 5–10, given how cheap each run is on this
   hardware — ≈4 minutes per architecture×seed combination) to replace `300k-pilot-experiments.md`
   Finding 2's "Inconclusive" verdict with a real winner, OR a confirmed "architecture choice does not
   matter at this scale" conclusion that would itself justify picking B (the primary candidate) on
   design-simplicity grounds rather than a measured edge.
3. Inspect whatever REAL existing Pro-scale config exists in this repository before inventing parameter
   counts for Stage A-D (per Part VII's explicit instruction: "inspect real existing Pro configs, not
   invented counts"). At the time of this report, no `training/nla/*/pro*` or equivalent directory was
   found in this repository (see `00-stage0-stage1-audit.md`'s inventory); if one is added by a parallel
   workstream before Stage A starts, it must be read and reconciled with this design before any Pro
   training begins.

## 2. Chosen architecture family to scale (conditional)

**Primary candidate: Architecture B (Shared Backbone, Dual Specialists)** — chosen on
design-simplicity and specialization-clarity grounds (clean language/execution separation while
sharing the expensive recurrent trunk), consistent with Part I's "two cooperating specialists sharing
persistent typed working memory," PENDING the Sec 1 re-run resolving whether B, C, or neither
measurably beats A at larger scale/more seeds. If Stage 4 iteration (addressing the Sec 3 gap) changes
this conclusion, this section must be revised before Stage A starts — it is not a sunk decision.

## 3. Staged training plan (A→B→C→D→joint, per Part VII)

All stage letters below are Part VII's PRO-TRAINING stages, distinct from (and not to be confused
with) this program's own Architecture-comparison labels A/B/C from the pilot — renamed here with a
`Pro-` prefix to avoid collision.

| Stage | Name | Data | Goal | Gate to proceed |
|---|---|---|---|---|
| Pro-A | Language-only warmup | Pilot's 12-family text + a materially larger, more-diverse wording set (addressing Sec 3's hypothesis 1) | `parsed_types` / intent understanding converges on an EXPANDED, still train/val/test-disjoint wording set | Validation `parsed_types` episode-exact accuracy ≥ a pre-registered threshold (to be set once Pro-scale data exists; not invented here) |
| Pro-B | Execution-only warmup | Synthetic trajectories with GOLD `parsed_types` given (bypassing language) | Tool-selection/operand/goal/done heads converge on the full tool registry under free-running (not just teacher-forced) conditions | Free-running execution-only end-to-end exactness materially above the pilot's 10–20% band |
| Pro-C | Joint training | Full pipeline, both modules live | Combined free-running end-to-end exactness on a FRESH (not reused) held-out set | Must exceed Pro-A/Pro-B run independently in series (i.e. joint training must not regress either sub-skill) |
| Pro-D | Failure/recovery specialization | Synthetic tool-failure and ambiguity-injected trajectories, expanded beyond the pilot's single `tool_failure_recovery`/`ambiguous` families | Replanning / unresolved-marking behaves correctly under a wider failure-mode distribution | Failure-recovery end-to-end exactness within some tolerance of the non-failure baseline (no silent fabrication) |
| Joint optimization | All data, all losses | — | Final acceptance run | Full Part VII Phase 2 acceptance criteria, re-checked, not assumed |

Each stage must checkpoint with the SAME self-describing format already implemented
(`torch.save` including `total_params`, `param_breakdown`, full `history`, tokenizer vocab — see
`training/nla/m23-uir/scripts/m23_trainer.py`), extended to also save optimizer/scheduler/RNG state so
a stage can be resumed deterministically (Part VIII) — **not yet implemented**; the pilot trainer
currently saves optimizer state but not RNG state, and has no scheduler (flat LR). This gap must be
closed before Pro-stage training starts, since Pro-stage runs are expected to be long enough that
resumability actually matters (the pilot's ≈4-minute runs did not need it).

## 4. Controlled comparisons required before committing to a final Pro architecture (Part VII)

Per the directive: "controlled comparisons (fully shared / shared+adapters / partially shared) on real
param count / inference cost / memory / quality." None of these three specific configurations
(particularly "shared+adapters") exist yet even as code — the pilot's Architecture B is "fully shared
trunk + separate head specialists," which is a POINT on this spectrum, not the full spectrum. Building
a "shared backbone + low-rank adapter per specialist" variant (Architecture B′) is in-scope DESIGN work
for this document but is **not implemented**: it would reuse `m23_model.TextEncoder` and
`m23_model.ArchitectureB`'s memory cell, inserting a small per-specialist LoRA-style adapter
(rank ≤ 8) before each head, adding on the order of a few thousand parameters per specialist — small
enough to stay within a comparable pilot-scale budget if this comparison is run BEFORE Stage A, at
pilot scale, rather than deferred to full Pro scale (cheaper to discover a dead end at 300K than at
Pro scale).

## 5. Throughput / memory benchmarking (required before Stage A, partially available now)

Measured at pilot scale on this session's hardware (2 vCPU, 3.8 GiB RAM, no GPU):

| Architecture | Train throughput | Checkpoint size | Params |
|---|---|---:|---:|
| A | ≈680 rows/sec (4.0–4.6 s/epoch @ 3,120 rows) | 3.57 MB | 293,403 |
| B | ≈560–660 rows/sec (4.7–5.6 s/epoch) | 3.55 MB | 291,953 |
| C | ≈570–690 rows/sec (4.5–5.5 s/epoch) | 3.59 MB | 295,961 |

Free-running evaluation throughput: ≈210 rows/sec per checkpoint (420 test rows in ≈2 s). These numbers
are at 300K-parameter / 3,120-row scale and **do not extrapolate linearly** to Pro scale (real Pro
params/data are not yet known — see Sec 1 item 3). A dedicated throughput benchmark must be re-run once
a real Pro-scale config is available, before committing to a training schedule; estimating it now would
violate the directive's "never fabricate or truncate results" constraint.

## 6. Exact continuation command, if this session's state is picked up later

```bash
# 1. Re-verify the pilot gate is still open (or has since closed) before doing anything else:
cat reports/m23-uir/300k-pilot-experiments.md   # Sec 7
cat reports/m23-uir/300k-failure-analysis.md    # Sec 3

# 2. If pursuing more pilot seeds to resolve Finding 2 (Inconclusive) first:
cd training/nla/m23-uir/scripts
python3 m23_trainer.py --epochs 50 --batch-size 32 --seeds 17,29,43,61,73,89 --archs A,B,C
python3 m23_evaluator.py --split test --archs A,B,C --seeds 17,29,43,61,73,89

# 3. If pursuing Stage 4 failure-driven iteration on the multi-output/chain gap first (recommended,
#    since it blocks the pilot gate regardless of seed count):
#    implement hypothesis 2 from 300k-failure-analysis.md Sec 3 (an explicit ref-binding auxiliary
#    loss) as a NEW, clearly-versioned addition to m23_trainer.py's compute_loss, preserving the
#    current loss terms, then rerun the same 9-combo comparison and compare against the numbers
#    already recorded in 300k-pilot-experiments.md Sec 6 (do not overwrite that report's numbers --
#    append a dated new results section instead).

# 4. Do NOT start any `Pro-*` stage training until Sec 1's pre-conditions above are satisfied.
```

## 7. Resource reality statement (per Part XVIII)

No GPU is available in this environment (`nvidia-smi` absent, `torch.cuda.is_available()` False,
directly verified this session — see `300k-pilot-experiments.md` Sec 1). All Pro-stage design above
assumes CPU-only training continues to be the constraint unless the environment changes. If Pro-scale
data/model size make CPU training impractical within session time limits, Part VI's fallback applies:
finish the Pro architecture design + a real throughput benchmark + a verified INITIAL Pro stage with
checkpointing, then hand off via a deterministic resumption script — never fabricate or truncate
results to appear further along than actually completed.
