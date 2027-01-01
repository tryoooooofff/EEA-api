# M15.16.2.14B — 20M language student retention pilot

CPU-only, frozen paired evaluation; no model training performed. The working source snapshot is `caa7ceb91632a90528e966305c68b80039df866a`; the active branch is `arena/eb2fd297-eea`. Public report and summary JSONs are in this directory. Checkpoint paths and results are experiment-specific and documented in the checkpoint manifests and recovery report.

`sealed/` contains the private authored inputs and labels, licensed external text selections, generator, per-item NLLs, raw predictions and blinded human review; it is explicitly Git-ignored. Never publish these files or append them to public releases. This private workspace copy has not been backed up to an authorized private store.

Runtime used Python 3.11.2, PyTorch 2.2.2, NumPy 1.26.4, SentencePiece 0.2.3 and two CPU threads. Run with the `PYTHONPATH` pointing to an installation of these dependencies:

```
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python test_evaluate.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python checkpoints.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python audit_overlap.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python verify_math.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python evaluate.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python summarize_categories.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python summarize_relevance.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python summarize_generation.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python evaluate_external.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python verify_reproducibility.py
```

These scripts expect the original and adapted files at the paths recorded in `checkpoints.py` and `evaluate.py`; edit those paths only in a private copy if the files are relocated. The prior CPU training script is copied as `prior_cpu_pilot_reference.py` for provenance only; **do not run it during this evaluation mission**. The evaluator writes only aggregate public metrics and private predictions; no optimizer is created or training step performed.

External source material attribution and limitations: see `M15_16_2_14B_DATA_PROVENANCE.md`. The adapted checkpoint could not be published/re-downloaded; see `CLEAN_RECOVERY_REPORT.md`. Neither model is promoted.

Post-hoc floor probes: `score_math_targets.py` separately measures gold answer token NLL with/without EOS; `score_math_ranking.py` compares a correct numeric candidate to its value plus one. These are diagnostic likelihoods, not generated accuracy; neither repairs predictions. Summaries are `M15_16_2_14B_MATH_TARGET_NLL.json` and `M15_16_2_14B_MATH_CANDIDATE_RANKING.json`, detailed per-item records remain sealed.
