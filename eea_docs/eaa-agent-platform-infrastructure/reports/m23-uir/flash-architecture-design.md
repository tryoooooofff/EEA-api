# NLA M11 Flash Model Development — Architecture Design & Parameter Accounting

> **PATH REDIRECTION NOTICE** (same collision, same precedent as the rest of this program — see
> `00-stage0-stage1-audit.md`). The Flash directive's requested paths `training/nla/m11/...` and
> `reports/m11/flash-*.md` are occupied by an unrelated, already-completed milestone ("NLA M1.1 —
> Compositional Relation Reconstruction, Clause-Level Intent and Controlled Retraining", experiment
> `eea-nla-m11-20261124-01`). This whole program — of which Flash is a continuation — already redirected
> `training/nla/m11/`→`training/nla/m23-uir/` and `reports/m11/`→`reports/m23-uir/` back at Stage 0.
> Flash follows the identical redirection: code/data/checkpoints live under
> `training/nla/m23-uir/{scripts,checkpoints/flash}/` with a `flash_` filename prefix (mirroring the
> `s4_`/`s5_`/`s6_` convention), and reports live here, under `reports/m23-uir/flash-*.md`.

## 1. Executive summary

**Status: Completed.** Two new ~1M-trainable-parameter architectures, **Flash-A** (width-only scale-up)
and **Flash-A+** (width + depth scale-up), were designed, implemented, parameter-audited, unit-tested
(7/7 new tests passing, `flash_tests.py`), and both land cleanly inside the directive's 800K–1.2M
trainable-parameter target band — Flash-A: **1,134,438** params (3.67× the 300K baseline's 309,378);
Flash-A+: **1,143,002** params (3.70×). Both were trained end-to-end and evaluated free-running against
the frozen Stage 6 `s6_dev`/`s6_acceptance` splits; results are in
`flash-training-and-evaluation-results.md`.

## 2. Why a fork of `s6_model.py`'s Architecture A++, not a new topology from zero

Per `stage6-priority5-failure-driven-iteration.md` and the full Stage 6 per-architecture sweep,
**Architecture A++** (`s6_model.ArchitectureAPlusPlus`) was the most complete, best-diagnosed Stage 6
topology:

| Architecture | Persistent cross-specialist channel? | Scoped failure-feedback path? |
|---|---|---|
| A | No (one-shot `.detach()`'d handoff only) | No |
| A+ | Yes (generic `shared_memory` loop) | No |
| **A++** | **Yes** | **Yes** |
| A+++ | Yes | Yes (+ experimental, least load-bearing FiLM adapter) |

A++ is therefore the architecture most worth scaling up, rather than re-deriving a fifth brand-new
topology without first establishing whether scale alone helps the ALREADY-best-wired design.

## 3. Flash-A — WIDTH-only scale-up of A++

Identical `forward_step`/`init_episode` control flow to `ArchitectureAPlusPlus`; only
`d_model`, `lang_hidden`, `exec_hidden`, `memory_dim`, `feedback_dim`, and the two heads' trunk widths
grow. Dimensions: `d_model=96, lang_hidden=224, exec_hidden=272, memory_dim=88, feedback_dim=28,
lang_head_hidden=88, exec_head_hidden=112` (vs. A++'s `44/106/144/40/12`).

### Parameter breakdown (vocab=408)

| Component | Flash-A params | 300K A++ params | Ratio |
|---|---:|---:|---:|
| embedding | 39,168 | 17,952 | 2.18× |
| language_specialist (embed-GRU + lang cell + head, minus embed row above) | 620,986 | 138,626 | 4.48× |
| execution_specialist (exec cell + exec head) | 429,400 | 142,268 | 3.02× |
| shared_working_memory (`memory_writer`) | 43,736 | 10,040 | 4.36× |
| failure_feedback | 1,148 | 492 | 2.33× |
| **Total trainable** | **1,134,438** | **309,378** | **3.67×** |

Deployment package size (checkpoint `.pt`, fp32 state_dict + optimizer state): Flash-A ≈ 13.9 MB
on disk (`flash-FlashA-seed17.pt`), vs. the 300K A++ checkpoint's ≈ 3.95 MB (`stage6-Aplusplus-
seed17.pt`) — a ≈3.5× size increase, consistent with the parameter ratio (optimizer state roughly
doubles the raw-weight byte count for both, so the ratio of total file sizes tracks the ratio of raw
parameter counts closely).

## 4. Flash-A+ — WIDTH + DEPTH scale-up

Starts from Flash-A's general budget but trades some width for depth: a **2-layer** language-encoder
GRU (`FlashTextEncoder(num_layers=2, dropout=0.1)`, vs. Flash-A's/A++'s single layer) and a
**2-hidden-layer MLP trunk** (`Linear→GELU→Linear→GELU`) in both `FlashLanguageHeadDeep` and
`FlashExecutionHeadDeep`, vs. Flash-A's single-hidden-layer trunks. Dimensions: `d_model=88,
lang_hidden=196, exec_hidden=240, memory_dim=80, feedback_dim=24, lang_head_hidden=72,
exec_head_hidden=96, encoder_layers=2`.

### Parameter breakdown (vocab=408)

| Component | Flash-A+ params |
|---|---:|
| embedding | 35,904 |
| language_specialist | 715,754 |
| execution_specialist | 355,400 |
| shared_working_memory | 34,960 |
| failure_feedback | 984 |
| **Total trainable** | **1,143,002** |

`flash_tests.py::test_flash_a_plus_is_strictly_deeper_than_flash_a_not_just_wider` asserts this is a
genuine STRUCTURAL depth difference (more GRU layers, more `Linear` layers per trunk), not merely a
different parameter count that happens to arise from width choices alone — the same "never change width
and depth in the same comparison without labeling which is which" discipline Stage 6 applied when
separating A+'s generic memory gate from A++'s scoped failure-feedback addition.

## 5. Tokenizer / data-artifact compatibility (explicit, verified)

Per the Flash directive's "do not substitute incompatible encoder or tokenizer artifacts" constraint:
Flash reuses, byte-for-byte:

- The **same 408-token vocabulary** (`data/stage6/tokenizer.json`), loaded via `Tokenizer.load(...)`
  in `flash_trainer.py` — never re-fit. `flash_trainer.py::main()` asserts the file exists and the
  loaded vocabulary is non-degenerate before training can start.
- The **same `FEATURE_DIM`-wide step-feature encoding** (`s6_state.build_step_features`, imported
  unchanged) — Flash never touches the input representation, only the model that consumes it.
- The **same `train`/`s6_dev`/`s6_acceptance` dataset files** (8450/1139/894 rows, 0 integrity errors,
  0 value mismatches — unchanged from Stage 6 Continuation Priority 5's final regenerated data).
- The **same data pipeline functions** (`load_rows`, `encode_row`, `pad_batch`,
  `run_model_over_episode`, `compute_all_class_weights`, `compute_loss`, `gradient_diagnostics`,
  `evaluate_step_accuracy`) — imported directly from `s6_trainer.py` into `flash_trainer.py`, never
  reimplemented, so there is no risk of the two pipelines silently drifting apart.
- The **same free-running evaluation harness** (`EpisodeSimulator`, `score_episode`,
  `evaluate_checkpoint`) — imported from `s6_evaluator.py` into `flash_evaluator.py` with only
  `ARCHITECTURES` monkeypatched to `flash_model.ARCHITECTURES` (verified architecture-agnostic: these
  functions only ever call `model.init_episode(...)`/`model.forward_step(...)`, never anything
  architecture-specific).

This means the Flash-vs-300K comparison in `flash-training-and-evaluation-results.md` isolates the
MODEL CAPACITY variable as cleanly as this program's tooling allows — everything else (data, encoding,
loss functions, class weighting, evaluation protocol) is identical.

## 6. Scope calibration (explicit, honest)

The full Flash directive describes a much larger program (Phases A–F curriculum, 11 deliverable
reports, full semantic-parsing heads for entity-span tagging / relation extraction / dependency
graphs). Given this session's CPU-only, 2-vCPU/3.8-GiB-RAM sandbox (same Stage 0 hardware audit this
whole program has operated under throughout), this continuation scoped down to the single
highest-value, most directly answerable question the directive poses: **does scaling the best-
developed Stage 6 architecture to ~3.7× its parameter count, with everything else held fixed, change
end-to-end performance** — and trained/evaluated that experiment to completion rather than attempting
the full curriculum superficially. Full entity-span/relation-extraction/dependency-graph heads remain
**designed but not implemented** (same honest-labeling precedent `s6_state.py`'s own module docstring
already established for Stage 6's Language Intelligence targets) — see
`flash-consolidated-report.md` Section 4 for the complete status ledger against the directive's
required vocabulary.
