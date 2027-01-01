# M15.16.2.15 — interrupted before SFT

Read `M15_16_2_15_FINAL_REPORT.md` and `M15_16_2_15_DATA_QUALITY_REPORT.md`. This directory contains **exploratory development diagnostics**, not an SFT model or independent benchmark. No trained checkpoint or sealed benchmark exists.

`diagnose.py` uses Python 3, CPU PyTorch and sentencepiece; the two separately saved backups are expected under `/home/user/EEA/.local/m15_16_2_15/checkpoint-backups/`. `prepare_data.py` is a *candidate inspection tool only* and refuses to proceed if the locally restricted prior-80 and Heldout140 exclusion inputs are missing. It also verifies the SHA of every input source. Paths are intentionally local in this partial investigation and must be adapted for a different machine.

The public source files are identified by exact GitHub repositories, paths, pinned commits and hashes in `SOURCE_MANIFEST.json`. Acquire only the listed train files at those commits with an authorized GitHub connection and check each SHA-256 before use. The candidate pool also requires the locally private prior evaluation questions as exclusion material; those materials were never published and remote recovery is not verified. No sealed labels should be added to Git or a public release. The Dolly file is inspected but never used in the pool. BiToD and CMRC candidates have serious quality and use-policy caveats in the quality report.

Model-free tests (using an environment containing sentencepiece):

```sh
PYTHONPATH=/path/to/python/deps:training/nla/m23-uir/m15_16_2_15 python3 -m unittest -v training/nla/m23-uir/m15_16_2_15/test_prepare_data.py
```

Do not train on `train_candidates.jsonl` as if it were approved. No trainer is supplied because the data-quality and benchmark gates have not passed. Do not change the website to select an untrained model.
