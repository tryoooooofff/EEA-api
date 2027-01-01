# 20M → expanded-model parameter experiment

## Question and design

Test whether additional transformer capacity can improve this task family, using the current 20M checkpoint as the transferable initialization. The only available trained weights in this environment are 20M; the repository has a larger architecture configuration but no trained ≥100M checkpoint. A from-scratch 104M run would therefore be undertrained and not a useful 3h capacity test.

The source is the frozen v35 baseline at 8,000 updates / global step 52,465 (`c2884245…f5725a`). It is expanded to a 95,377,152-parameter LM core (about 4.74× the 20,108,160-parameter source) using `d_model=768`, 14 layers, 12 heads, and `d_ff=1152`. The 104M system config's additional auxiliary heads are not part of the LM/SFT path, so the implemented core has 95.38M trainable parameters.

Initialization duplicates the source hidden channels, maps the first six blocks into the wider model, scales the residual projections and tied embedding halves to preserve the source function, and initializes eight added blocks as residual identities. A four-prompt, non-final logit preflight passed with **zero next-token argmax mismatches**; maximum absolute logit difference was 0.0414 and mean absolute difference 0.0022–0.0038 across prompts. This is numerically close, not bit-identical, and remains a transfer-initialization experiment rather than a clean from-scratch scaling law.

## Training and comparison

- Up to 10,200 seconds of training (2h50m), plus setup and evaluation; two CPU threads.
- Same v35 replay/pilot data, category weights, 2% pilot sampling, target construction, and 7e-6 AdamW learning rate / 0.01 weight decay. Adam state is freshly initialized because the expanded parameter shapes differ. Gradient checkpointing and non-foreach AdamW are enabled for the 4 GiB sandbox memory limit.
- The comparison is to the **frozen** 20M 8k checkpoint's existing non-final dev outputs. There is no simultaneously trained 20M control arm, so any gain is evidence that the expanded/continued system can help, not a perfectly compute-matched estimate of parameter-count causality.
- Final evaluation uses only the existing 32-row v35 pilot dev and 20-row v33 `dev2`; it does not run the 128-row v38 suite or read/run sealed/final data.

## Storage and safety

During training, large model and Adam checkpoints were kept in `/tmp`. The **final step-62,781 follow-up checkpoint** (model, AdamW state, Python sampling RNG, CPU Torch RNG, counters, and model config) is now archived as SHA-256-verified 45 MiB chunks under `model-artifacts/step-62781/` in the private Git repository. The archive contains the active latest slot only; it does not include the earlier 3h checkpoint or the older fallback slot. See [`CHECKPOINT_ARCHIVE.md`](CHECKPOINT_ARCHIVE.md) for reconstruction, verification, and resume commands. No public release was created.

To fit the expanded AdamW model under the 4 GiB cgroup limit, each runner temporarily parks only inactive model/optimizer checkpoint directories from `/dev/shm` in `/tmp`, verifies their SHA-256 hashes, and restores them in a `finally` block. This does not touch `/dev/shm/eea_v36` datasets, the v35 exclusion files, or any final/sealed content.

The runner and preflight report are saved alongside this file. While a run is active, progress is appended to `run/scale_events.jsonl`; final summaries are written by `evaluate_scale.py`.
