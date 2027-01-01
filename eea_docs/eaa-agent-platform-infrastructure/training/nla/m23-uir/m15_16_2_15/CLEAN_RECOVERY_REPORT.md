# Recovery status — partial

Two fresh same-host, non-reflink backup files of the original and adapted checkpoints were SHA-256 checked. `diagnose.py` loaded those copies with `weights_only=True`, strict key matching and an actual CPU forward/generation pass. The frozen architecture and tokenizer came from the existing workspace; this is **not** a clean-environment remote recovery.

Earlier 14C `model-artifact-v1/REMOTE_RECOVERY_REPORT.md` documents the adapted checkpoint's remote Git fetch, hash, strict load and forward test. Earlier 14B `CLEAN_RECOVERY_REPORT.md` documents original-model recovery from EEA-sources and tensor comparison; the local reassembly hash differs from the raw source parts. These historical reports do not recover this mission's candidate data or private exclusion inputs.

No Arm A/B weights or optimizer state exist, and no new release was uploaded or downloaded. The candidate pool and downloaded sources are on ephemeral `.local`; the pool is unapproved and should not be used as training data. Prior sealed exclusion material has no verified private remote backup. Consequently, source plus manifests alone are not an independently demonstrated end-to-end recovery. Do not merge based on this report.

After the partial source commit was pushed, an empty Git repository fetched branch commit `a5424f84ff0e4832d30dd0f52e820f0627f4ab6b`, extracted `prepare_data.py`, verified SHA-256 `31654bc08d4b81bfec4ed53f0058a20f7d3120d62e69be42f340fc5f935b3b70` against the workspace, and compiled it. Only this source file was tested; data and model end-to-end recovery remains unverified.
