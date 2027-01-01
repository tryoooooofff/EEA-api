# 95M continuation checkpoint archive

The final `expanded95m_direct6h` snapshot is at global step **62,781** after **10,316 cumulative updates** from source step 52,465. This is the current latest checkpoint, not the older rotating fallback slot.

## What is archived

`model-artifacts/step-62781/` contains the exact model and optimizer files named by the final checkpoint pointer, split into ordered **45 MiB** parts so each Git blob stays below GitHub's per-file limit. `artifact_manifest.json`, `SHA256SUMS`, and the restore script record and verify each part and the reassembled file hashes.

- Model: 381,555,698 bytes; SHA-256 `41e8f36db1356b3f31dcf43b0c6f5d2b041024f7dc2f8f4583259be5de550ebc`.
- AdamW optimizer: 763,130,544 bytes; SHA-256 `22a9e37e997b13b66573f2d2865a911d2be3ff6d160420059ef81e02d41053be`.
- The optimizer bundle includes Adam moments and step state, the Python sampling RNG state, and the CPU Torch RNG state. The model bundle includes its architecture configuration and run metadata (step/update counters, sampling counts, token counts, training time, and source model hash).
- The archive's `latest.json` uses relative paths. `restore_checkpoint.py` reconstructs the files and writes a runtime pointer with absolute paths.

The archive is in the **private** `tryoooooofff/EEA` Git repository. It does not include the 3h intermediate checkpoint or the prior rotating slot, and no public release was created. Required training code, tokenizer, and non-final datasets are already tracked in this repository; their hashes are recorded in the artifact manifest.

## Restore and verify

From a clean checkout that includes this archive, in the repository's PyTorch and SentencePiece training environment:

```bash
cd eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_39
python restore_checkpoint.py --output /tmp/eea_parameter_scale_6h/large95m
python verify_checkpoint.py --output /tmp/eea_parameter_scale_6h/large95m
```

The restore command verifies every archived chunk and both reconstructed SHA-256 hashes; it refuses to overwrite existing checkpoint files. The second command goes through the same strict model/optimizer/RNG load path used for resume, checks optimizer moment shapes and finiteness, and checks the recorded counters. It performs **no optimizer update, forward pass, or evaluation**. Use a fresh output directory if the default path already contains files.

## Continue training

When ready to resume, point the training code at the restored directory (the default is shown; use the same path passed to `--output`):

```bash
EEA_SCALE6H_OUT=/tmp/eea_parameter_scale_6h/large95m \
  python train_scale_6h.py --resume --seconds 21600
```

`train_scale_6h.py` restores the saved AdamW moments and both RNG streams, verifies the checkpoint hashes, continues the recorded counters, and retains the experiment's configured AdamW learning rate (`3e-6`). The runner remains limited to the existing non-final training sources described in `README.md`; do not substitute sealed/final data or run the full v38 suite as part of this archive procedure.
