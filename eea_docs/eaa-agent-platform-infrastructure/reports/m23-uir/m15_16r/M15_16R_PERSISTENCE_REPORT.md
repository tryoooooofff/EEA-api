# M15.16R Persistence & Recovery Simulation Report

## 1. Current Repository Persistence State (`0ad4a40` / `arena/1da1aa1e-eea`)
- **Preserved Prerequisites (`11 / 11` EXACT in Git `0ad4a40`)**: `S2-12M` (`a604e35a...`), `s2_bilingual_12k.json` (`fbe3424c...`), `M15_5_DualMode-seed43.pt` (`81b79a5e...`), `M15.13` Modules A–D, `M15.14` Modules C–D, `m15_14_heldout_80q.jsonl`, and `m15_14/final_heldout_evaluation.json`.
- **Unrecoverable M15.16 Artifacts (`0 / 16` in Git & External Storage)**: No copy of `training/nla/m23-uir/m15_16/` or `reports/m23-uir/m15_16/` exists in `main`, `origin/arena/ae3c428d-eea`, PR #16, GitHub Releases, or `tryoooooofff/nla-model-assets`.
- **Clean-Directory Restoration Test**: Verified byte-exact restoration (`sha256` match = `True`) and CPU forward pass (`273.2 ms`) for the surviving `S2-12M` backbone and `s2_bilingual_12k.json` tokenizer in `/tmp/m15_16r_restore_sim_*`. M15.16 restoration could not be simulated because original M15.16 files are absent.

## 2. Hardening Rules for Future Persistence (Once Original Files Are Restored)
1. Never leave `m15_16/` (`< 16 MB` total without intermediate `.pt` files) untracked across Arena sandbox turns; commit directly to Git on a recovery branch (`recovery/m15-16-original-artifacts`) and verify `git ls-tree -r --name-only HEAD | grep m15_16`.
2. Keep heavy intermediate `.pt` optimizer checkpoints (`> 50 MB`) outside Git (`.gitignore` + GitHub Release assets) so total repository patchset stays well below Arena's ~128 MB snapshot cap.
3. Gate any PR merge with `gh pr view <PR> --json files` to verify expected directories are physically present in the PR diff before merging.
