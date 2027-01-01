# v37 one-hour prompt and output-budget diagnostic — results

## Scope and completion

The frozen 128-question suite (SHA-256 `e80d6c6ad6a16992756e9073dea6a791012509504656c2379a4e9d895e281c33`) was evaluated greedily under four paired conditions: `plain_32`, `target_focused_32`, `plain_96`, and `target_focused_96`. The run stopped at the hard deadline, 2026-12-16 20:15:22 UTC; it did not start further questions after that point.

| Checkpoint | Questions | Generations | Completion |
|---|---:|---:|---|
| D44465 | 128/128 | 512/512 | Complete |
| B50465 | 128/128 | 512/512 | Complete |
| E50465 | 92/128 | 368/512 | Partial; stopped by deadline |
| **Total** | **348 question-rows** | **1,392/1,536** | **E50465 has 36 unrun questions (144 generations)** |

The partial E50465 prefix contains all 48 natural-math questions and 44 of 48 natural-reading questions; no controlled-reading questions were reached. All completed raw rows are retained in `run/`. No training, weight changes, or v36 reruns were performed.

## Main paired results

In every completed question/condition cell, the primary correctness count was zero. For D44465 and B50465 this is 0/128 in each of the four conditions; for the observed E50465 prefix it is 0/92 in each condition. Strict and currency-tolerant math correctness were also 0 in all 48 math questions per checkpoint. Reading exact match was 0 in all observed reading rows.

The output budget clearly changed termination behavior, but did not rescue judged task accuracy:

| Checkpoint (n) | No-EOS at `plain_32` | `target_focused_32` | `plain_96` | `target_focused_96` |
|---|---:|---:|---:|---:|
| D44465 (128) | 89 | 78 | 48 | 31 |
| B50465 (128) | 91 | 88 | 42 | 36 |
| E50465 (92) | 81 | 75 | 31 | 25 |

Thus 96 tokens reduced no-EOS outputs versus 32 tokens for both prompt styles in every observed checkpoint. This is evidence that the short budget often truncates generation, not evidence that extra tokens produce correct answers on this suite.

Mean natural-reading F1 was low and the prompt-focus direction was not consistent across checkpoints (condition order as above): D44465 `0.0237, 0.0182, 0.0202, 0.0168`; B50465 `0.0240, 0.0363, 0.0233, 0.0322`; E50465 `0.0199, 0.0265, 0.0180, 0.0248` (44 observed reading items). None yielded an exact match. On the 16 controlled bilingual pairs, the two prompts' outputs were identical for D44465 in `4, 8, 4, 8` pairs and B50465 in `7, 5, 7, 5` pairs across the four conditions; correctness remained zero. E50465 did not reach these pairs.

## Interpretation and limits

This diagnostic does **not** separate a prompt/goal-attention failure from a broader task-performance limitation: judged correctness is at floor in every condition, so neither intervention has successful items to compare. The larger generation budget consistently reduces non-EOS termination, but does not improve correctness here. Target-focused wording causes some output/F1 changes, with mixed directions across checkpoints and no exact-match gains. Treat the results as a narrow description of these pinned checkpoints, prompts, decoding budgets, and this small suite—not as a causal verdict, a parameter-scale comparison, or a general capability ranking. The suite uses limited train-split and controlled items; metrics and references can also miss semantically valid responses.

## Validation and artifacts

`verify_prompt.py` recomputed scores against the frozen suite, checked model pins, row IDs/order and summary consistency, and reported D44465 128/128, B50465 128/128, E50465 92/128. `audit_prompt.py` produced paired descriptive counts only (no significance tests or population inference). See `run/verification.json` and `run/paired_audit.json`; per-question outputs and model summaries are `run/{D44465,B50465,E50465}*.{jsonl,json}`. The run was stopped at the deadline; the incomplete E50465 result is intentionally preserved as partial rather than filled by a later rerun.
