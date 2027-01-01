# Clean recovery verification — 14C

## Original checkpoint

Prior 14B performed an actual clean clone of `tryoooooofff/EEA-sources` at `440d64e6c76a4497d225711fdcece018187be7ee`, reconstructed the checkpoint from its extracted members and strictly loaded/inferred it. Every tensor and configuration value matched the separate working original; rebuilt archive bytes differed. See the unchanged 14B `CLEAN_RECOVERY_REPORT.md` and `recovery_results.json`. In 14C the separate working original was re-hashed to `8b0f2938b9217ba06ac9eff0db7d98700a7e028ef2e3cc262592419e84b658c8`, identical to its recorded baseline. Original has not been overwritten. No new remote original download was necessary or claimed in 14C.

## CPU-adapted checkpoint — local archive recovery only

- Exact input and separate version-named copy each 80,449,902 bytes, SHA-256 `73548961dddf55e219d2967083197bfd6b9cab48a532220cd0f61b515fb5fd3b`; independent file inodes and byte-for-byte `cmp` checked.
- Uncompressed tar package: 80,455,680 bytes, SHA-256 `edac26771b3c8ecf4458a857b2c7f554ca2d5f122bc897c19d45e07727812365`.
- Extracted the one expected regular file into a newly created local directory and re-verified its exact size and SHA; loaded with `weights_only=True`, architecture reconstructed from its own config, strict state-dict loading passed, 20,108,160 unique parameters, CPU pilot step 100 and arm `ce_lr_5e-5`. It is different from original by hash. The LR selection is also supported by the saved pilot report; see 14B manifest for qualifications.
- This was **not a remote download**. In keeping with no new evaluation, no new forward pass was run; 14B had already performed local finite-forward checks. The supplied verifier can run a forward smoke test on a future recovered remote asset when explicitly requested with `--smoke`.

## Sealed material — local archive recovery only

A mode-0600, **unencrypted**, local tar in a mode-0700 directory was recovered in a newly created local restricted directory. All 21 recovered files matched their respective original SHA-256 values and count; the individual inventory and private checksums remain locally restricted. File permissions do not protect against the workspace account, host administrators, workspace loss or accidental sharing. No private remote upload, remote recovery or proven anonymous-access denial occurred. Never upload it to a public repository or release.

## Blocked remote recovery

Authenticated GitHub API metadata identified `EEA-sources` as public, with `push` and `admin` true and target branch unprotected; one non-force retry of the pre-existing versioned source commit nevertheless returned HTTP 403. This is not a successful write and the precise enforcement cause is unknown. A prior 14B versioned EEA Release attempt failed at binary asset upload with EOF; no release was found, so this mission did not repeat the confirmed failure. Repository metadata currently marks EEA private, but an unauthenticated-looking API request unexpectedly returned HTTP 200 for it in this environment, so external denial could not be established independently. No authorized location with verified private access controls was established for sealed assets.
