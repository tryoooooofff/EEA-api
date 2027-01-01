# 20M bilingual language-student SFT research

This is an exploratory CPU experiment, **not a deployable model**. It uses the
frozen Language Student and SentencePiece tokenizer from M15.16.2.12 and ordinary
cross entropy. The scripts mask prompts and padding and supervise EOS. No arithmetic
student, larger teacher, RL, output-time calculator, or automatic answer repair is used.

- `build_train.py`, `build_basic_math.py`, `build_explanations.py`,
  `build_instruction_tasks.py`, and the two `build_synthetic_*` scripts prepare
  bounded pools, with source hashes and caveats in their manifests.
- `train_and_eval.py` runs paired A/B. `experiment_c.py` through `experiment_g.py`
  are iterative, different-budget explorations and are not causal equal-compute
  comparisons. The local absolute paths are intentional to avoid modifying old assets;
  adapt `LOCAL` when recovering on a different machine.
- `test_sft.py`, `audit_synthetic.py`, and `audit_synthetic_math.py` validate masking,
  numeric parsing and rule-generated labels. Rule validation is not a substitute for
  independent human review of natural language, QA context, or source permissions.
- `selection_manifest.json` is frozen using dev only before `evaluate_final.py`.
  That evaluation runs once and writes raw predictions locally, not into Git. It has
  an independent numeric final-answer parser, while some instruction checks use
  substring matching and can overcount. The two post-hoc dev diagnostics are not blind.
- `sealed/` is excluded from Git. Never commit or publicly release its questions,
  answers, seed, or raw predictions. The math benchmark's dev and sealed sets share
  operation structures and templates; numerical ranges differ but some training pools
  contain overlapping numbers and structures. The post-hoc structural diagnostic has
  only five examples per language/family and is not a pre-registered independent test.
- `replay_selected_optimizer.py` and `replay_fg_optimizer.py` attempt deterministic
  reconstruction of intermediate optimizer states; they save the optimizer only after
  a bitwise match with the already selected model weights. Constant learning rate has
  no scheduler state. Replay assumes the original libraries, data, and schedule; verify
  before using for resumption. `verify_recovered.py` strict-loads recovered weights,
  checks finite tensors and deterministic generation, and can test an optimizer step.

Source data have distinct licenses and may have historical pretraining contamination;
see the manifests and parent `SOURCE_MANIFEST.json`. Cropped QA context and automated
arithmetic consistency checks do not prove semantic correctness. Data provenance,
recovery verification, exact measured results, and limitations belong in the final
experiment report rather than an unsupported capability claim.
