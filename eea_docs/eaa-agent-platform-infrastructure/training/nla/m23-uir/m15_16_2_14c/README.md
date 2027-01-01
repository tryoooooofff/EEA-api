# M15.16.2.14C preservation package

No training or new evaluation. Read `M15_16_2_14C_FINAL_REPORT.md` and `CLEAN_RECOVERY_REPORT.md` first. The earlier CPU pilot script in this folder is a historical reference, **not** an instruction to train.

From repository root, with trusted source files and PyTorch 2.2.2 installed:

```sh
# New directory must not exist; verifies the expected source hash before copying.
python eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_14c/preserve_checkpoint.py SOURCE_CHECKPOINT NEW_PACKAGE_DIRECTORY

# Verify/extract the uncompressed tar to another NEW directory; local archive -> local recovery only.
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_14c/verify_recovery.py PACKAGE.tar NEW_RECOVERY_DIRECTORY
# Only after actually downloading from a remote store, add --smoke to run the required CPU forward smoke test.
```

Both scripts refuse to overwrite their new directories. The recovery script validates archive members, expected byte size, SHA, checkpoint metadata, strict loading and unique parameter count. Use only trusted PyTorch checkpoints even when loading with `weights_only=True`. `M15_16_2_14C_PUBLIC_SHA256SUMS` paths are relative to the repository root and may include workspace-only artifacts not present on another machine. Sealed content, per-file names and checksums stay in the restricted local directory and are not published.
