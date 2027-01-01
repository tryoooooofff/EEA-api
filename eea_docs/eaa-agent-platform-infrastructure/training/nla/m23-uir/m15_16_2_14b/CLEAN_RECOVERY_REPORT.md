# Checkpoint recovery report

## Original: clean external recovery PASS with archive qualification

- The original language Student was fetched anew into a clean directory by cloning `tryoooooofff/EEA-sources`, branch `arena/eb2fd297-eea`, at commit `440d64e6c76a4497d225711fdcece018187be7ee`.
- The remote contains the extracted PyTorch ZIP members, not the initial Kaggle `.pt` archive. Re-archiving the directory in a fresh clone gave SHA-256 `bc11dab4290ae041243e7a6fefb2eef35357fd3183fa993e118433ff02bd19fc`; the earlier reconstructed local archive was `8b0f2938b9217ba06ac9eff0db7d98700a7e028ef2e3cc262592419e84b658c8`. These ZIP byte hashes differ (metadata/packaging); this is not proof of altered tensors.
- Both recovered archives loaded strictly, and every tensor and configuration field was compared for exact equality. The clean model performed a finite forward inference. The pre-unzip Kaggle archive hash reported earlier, `65dbc69a7abb8c65718ba8e52350d8737a1a3617ef4491f6bbdc0b25f20329c2`, cannot be established from these differently packaged archive bytes alone.

## Adapted: local copy PASS; permanent recovery BLOCKED

- The existing adapted checkpoint and a second clean-directory **local copy** have identical SHA-256 `73548961dddf55e219d2967083197bfd6b9cab48a532220cd0f61b515fb5fd3b`; all tensors/configuration were identical; strict reload and finite forward succeeded.
- This is **not** a published-asset download. Writing the adapted checkpoint to the previously authorized `EEA-sources` repository was rejected with GitHub HTTP 403. An attempted versioned EEA release asset upload failed because `uploads.github.com` returned EOF; no release appeared in the API afterwards. There is no published adapted asset and no clean remote recovery, so mandatory persistence is incomplete.
- The non-force EEA-sources upload attempt is preserved as a local, unpushed commit `2730b0f` on the session branch inside the temporary `.local/eea-sources` checkout; `.local` is not a durable snapshot. The selected 76.72 MiB `.pt` also remains in the workspace's earlier CPU pilot directory. Do not depend on either as a verified permanent backup.
- To finish: reconnect GitHub with write access to EEA-sources, non-force push the same named session branch if its remote still permits a fast-forward, then clone from the resulting remote commit into a fresh directory and repeat SHA-256, strict load and inference. Alternatively use a user-authorized permanent store that this environment can both upload to and download from.

`recovery_results.json` records the executed local recovery assertions. No checkpoint was overwritten.
