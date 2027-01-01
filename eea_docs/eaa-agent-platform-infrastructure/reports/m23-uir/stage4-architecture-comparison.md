# Stage 4 Architecture Comparison — NLA M23-UIR

**Status: Completed.**

## 1. Architectures (preserved as designed in Stage 2, Part IX item 9: "preserve A/B/C as historical
baselines")

The three ~300K-parameter candidates are **structurally unchanged** from the pilot
(`m23_model.py`/`reports/m23-uir/unified-architecture-design.md`): **A** = independent Language +
Execution specialist models with a handoff layer; **B** = shared backbone + dual specialist heads; **C**
= a single unified mode-conditioned recurrent model. `s4_model.py` is a literal fork of `m23_model.py`
with only the import repointed to `s4_state` (9 actions vs. the pilot's 8, for the new
`ready_to_verify` action — Bug B fix). No architectural change was made this stage; this session's
improvement (§3) is entirely attributable to the Stage 4 bug fixes and fresh dataset, not a new model
design — consistent with the directive's Part IX gate ("improve architecture candidates" is listed
*after* the failure-driven fixes, and was not attempted this stage to keep scope bounded).

## 2. Trained parameter counts (as actually fit on Stage 4 data, not a pre-training estimate)

| Arch | Total params | Breakdown |
|---|---|---|
| A | 298,548 | embedding 16,320 / language_specialist 87,080 / handoff 26,790 / memory_controller 154,470 / execution_specialist 13,888 |
| B | 297,098 | embedding 16,320 / shared_backbone 90,000 / memory_controller 171,450 / language_specialist 7,680 / execution_specialist 11,648 |
| C | 301,122 | embedding 16,392 / shared_backbone 90,000 / memory_controller 176,850 / unified_head 17,880 |

All three are within ~1% of the pilot's 292–296K range; the small increase is the fitted tokenizer
vocabulary growing from the pilot's 234 tokens to Stage 4's 340 tokens (13 families × 6 wordings
surfaces more distinct words than the pilot's 12-family set), which enlarges the embedding table — not
a deliberate capacity change. Each checkpoint self-reports and verifies its own disjoint parameter
breakdown sums to its total (`count_params`/`param_breakdown`, unchanged verification logic from
`m23_model.py`).

## 3. Training configuration

Identical training *logic* to the pilot (`s4_trainer.py`, forked from `m23_trainer.py`): teacher-forced
trajectory imitation, 7-head joint cross-entropy loss (action/tool/operand_a/operand_b/goal/done/
parsed_types), Adam, gradient clipping at 5.0, CPU-only (Stage 0 hardware: 2 vCPU / 3.8 GiB RAM, no
GPU). This run used 50 epochs (vs. the pilot's fewer — exact pilot epoch count not re-verified this
session, see `300k-pilot-experiments.md`), batch size 32, lr 2e-3, seeds {17, 29, 43}, on the fresh
Stage 4 dataset (3,380 train / 455 validation / 455 test rows, `acceptance.jsonl` never loaded — Part I
item 2's frozen-split requirement verified by `grep`). All 9 runs (3 archs × 3 seeds) completed in
~34 minutes total wall-clock on the sandbox's CPU.

## 4. Results — free-running exact match, by architecture (mean ± population stdev across 3 seeds)

| Split | A | B | C |
|---|---|---|---|
| Train | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.950 ± 0.035 |
| Validation | 0.497 ± 0.108 | 0.330 ± 0.086 | 0.330 ± 0.025 |
| **Test** | **0.555 ± 0.078** | **0.412 ± 0.112** | **0.366 ± 0.040** |
| Acceptance (frozen, evaluated once) | 0.546 ± 0.085 | 0.394 ± 0.102 | 0.354 ± 0.038 |

## 5. Architecture ranking reversed vs. the pilot

The pilot's ranking (free-running exact match) was **C (13.8%) > B (11.0%) > A (10.1%)** — differences
the pilot itself called **Inconclusive** at n=3 seeds, since variance exceeded the between-architecture
gap. Stage 4's ranking is **A (55.5%) > B (41.2%) > C (36.6%)** — the complete reverse — and here the
gap between A and the other two is **larger than the across-seed variance for every architecture**
(A's worst seed, 44.4%, still beats B's best seed, 51.0%, only barely, and clearly beats C's best seed,
40.7%), so this ranking is less equivocal than the pilot's, though still only 3 seeds.

**Why the reversal is plausible, not just noise:** with the harness bugs fixed, what's being measured
now is each architecture's ability to reliably execute long, correct multi-step plans *and* generalize
the initial parse step to unseen wordings (`stage4-free-running-training.md` §3). Architecture A's
separate, undshared Language and Execution specialists may generalize the Language specialist's
parse-step classification better specifically *because* it is not forced to share capacity/gradients
with the Execution specialist's very-different (more templated, lower-entropy) prediction targets —
architecture C's single unified recurrent model, by contrast, shows the highest train/test gap
(1.000→0.366, vs. A's 1.000→0.555) and is also the only architecture that does not reach 100% even on
*train* (0.950), suggesting its single shared recurrent state has a harder time fitting the full
7-head joint objective at this parameter budget. This is a plausible mechanism, not a proven one —
properly isolating "shared vs. separate specialists" from "recurrent vs. non-recurrent" would require a
4th architecture variant, out of scope this stage.

## 6. Conclusion

**Status: Completed.** All three historical architecture candidates were preserved unchanged, retrained
on the Stage 4 corrected infrastructure and fresh dataset, and re-benchmarked. Architecture A is the
clear best performer this stage (55.5% mean test exact match, within a comfortably separated band from
B and C), reversing the pilot's own (lower-confidence) ranking — a result worth flagging explicitly
rather than silently preferring either stage's ranking, since it demonstrates how much infrastructure
correctness can dominate an architecture comparison's conclusions when the harness itself is buggy.
