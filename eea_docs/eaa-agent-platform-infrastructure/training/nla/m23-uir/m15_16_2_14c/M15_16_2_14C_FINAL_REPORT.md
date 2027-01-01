# M15.16.2.14C — Student checkpoint preservation

**Final status: `LOCALLY PRESERVED — REMOTE UPLOAD BLOCKED`**

This mission performed no training, new evaluation, model-weight conversion, quantization, compression or checkpoint modification. It did not alter the prior 14B report or its conclusions. No PR was merged. The actual session branch is `arena/eb2fd297-eea`, starting at `2e22003b28ecb90a3391111403aab1df5d2afe52`; the different branch name in the task was not used.

## Critical model assets

- **Original language Student** remains intact: `.local/nla-cpu-work/student.pt`, 80,450,651 bytes, SHA-256 `8b0f2938b9217ba06ac9eff0db7d98700a7e028ef2e3cc262592419e84b658c8`, unchanged from 14B. An original tensor-equivalent Student was already independently recovered from the public `EEA-sources` clone in 14B. The original pre-unzip Kaggle archive hash cannot be inferred from this repacked archive.
- **Adapted language Student found**: `eaa-agent-platform-infrastructure/training/nla/mini_language_distill/cpu_local_pilot/run_20261213T183806657469Z/selected_cpu_student.pt`, 80,449,902 bytes, SHA-256 `73548961dddf55e219d2967083197bfd6b9cab48a532220cd0f61b515fb5fd3b`. Its recorded CPU pilot arm is `ce_lr_5e-5`, step 100. It is not the arithmetic Student and is not the original checkpoint.
- **Independent local copy**: `.local/m15_16_2_14c/public/NLA-20M-LanguageStudent-CPU-Adapted-Step100-LR5e-5.pt`, same exact bytes/hash and separate inode. Upload-ready, **uncompressed** archive: `.local/m15_16_2_14c/public/NLA-20M-LanguageStudent-CPU-Adapted-Step100-LR5e-5.tar`, 80,455,680 bytes, SHA-256 `edac26771b3c8ecf4458a857b2c7f554ca2d5f122bc897c19d45e07727812365`. These are same-workspace copies, not independent permanent storage; `.local` is excluded from persistent workspace snapshots.
- Local clean-directory extraction of the tar matched the checkpoint hash and size; strict CPU model loading verified 20,108,160 unique parameters and step/arm metadata. A new forward pass was not run because remote publication did not succeed and new evaluation was prohibited. Prior 14B reports finite forward checks.

## Restricted evaluation materials

Fresh evaluation inputs, predictions and answer-revealing materials remain separate from Git and Release assets. They were copied into an unencrypted, owner-only local archive; local recovery and individual checksums passed for all 21 files. Their filenames, answers and detailed checksums are in a separate restricted local inventory, not this public-style report. Local UNIX permissions are not encryption or durable backup; the workspace can disappear. **Permanent secure private storage and private remote recovery are not complete.**

GitHub API metadata reports the EEA repository as private, but an unauthenticated-looking request unexpectedly returned HTTP 200 for it in this environment. Since anonymous denial could not be independently verified and the environment may mediate requests, no restricted materials were sent there. `EEA-sources` is public and must never contain the sealed materials. The user needs to designate a verified access-restricted backup location or download and store the private archive securely themselves.

## GitHub diagnosis and required action

`gh` authenticated as the repository owner. GitHub reports `admin` and `push` permissions for both repositories and an unprotected `EEA-sources` session branch, but an attempted non-force push of the already prepared adapted artifact returned HTTP **403** again. API repository-level permission metadata does not establish this token's effective write permission; branch protection was not reported. Token restriction, repository policy or another enforcement cause remains unconfirmed. A prior main-repository Release asset upload failed with EOF; this mission did not repeatedly retry that failure. **Remote upload and clean remote recovery remain blocked**, and no new Release is claimed.

The user should download the verified adapted checkpoint immediately, then reconnect GitHub or grant the existing connection effective repository-content write permission for `tryoooooofff/EEA-sources`; alternatively provide a working authorized permanent artifact store with upload and download access. For sealed data, provide a separately verified private storage destination; do not upload it to a public repo. After uploading, retrieve each asset into a new directory and verify its checksum, architecture and CPU forward. Treat the sealed evaluation set as already exposed to this workflow, not a future fresh benchmark.

## Inventory and scripts

`M15_16_2_14C_ARTIFACT_MANIFEST.json` records public/non-sensitive assets, local paths, sizes, hashes, mtimes and persistence states. `M15_16_2_14C_PUBLIC_SHA256SUMS` verifies them. The private per-file SHA list and inventory are under `.local/m15_16_2_14c/private/` only. Previous CPU script, training summary/config and progress were copied byte-identically into this task directory so that their source and logs can be versioned without the checkpoint. The prior raw evaluation files remain in the restricted local archive. `preserve_checkpoint.py` and `verify_recovery.py` never overwrite the source checkpoint. See `CLEAN_RECOVERY_REPORT.md` for exact local verification and historical remote recovery distinctions.
