# M15.16.1 Artifact Preservation Plan

## 1. Root-Cause Analysis of M15.15 and M15.16 Snapshot Loss
1. **Observed Loss #1 (`M15.15`)**: `m15_15/` checkpoints, datasets, and scripts were absent from `main` (`4914298` and `0ad4a40`).
2. **Observed Loss #2 (`M15.16`)**: GitHub PR #16 (`0ad4a40a79cfbacf51a5661fbaa0ec95ac7b00e3`, merged from `bf38e5d701da2a49aa0ea21c4984539a5893b92e`) updated `.gitignore` and synced `m15`–`m15_14`, **but `gh pr view 16 --json files` confirms `m15_16_files: []`** — none of `training/nla/m23-uir/m15_16/` or `reports/m23-uir/m15_16/` were included in `bf38e5d` or any remote ref/release (`m14-stage2-kaggle-14m` is the only GitHub Release).
3. **Consequence for M15.16.1**: The `3,048`-example `m15_16_train.jsonl`, `m15_16_dev_60q.jsonl`, sealed `m15_16_heldout_140q.jsonl` (expected SHA-256 `917fe9bc5bbb9de6bc04a565c5a470f0291922d2bea72281bcf0a52dc0be2fa7`), all six M15.16 Python modules, YAML configs, and pilot artifacts are unavailable on disk or in Git.

## 2. Surviving Baseline Assets Verified on Disk (`m15_16_1_phase1_audit.json`)
| Asset | Path | Bytes | SHA-256 |
|---|---|---:|---|
| `S2-12M` FP16 Archive | `training/nla/m23-uir/m14/stage2/checkpoints/s2_12m_kaggle_14m_infer_fp16.zip` | `33,255,247` | `a604e35aa81a7f8e70a94eebb6b10d0c2b1336a7cb7ac111d41f3e734e6fc037` |
| `s2_bilingual_12k.json` | `training/nla/m23-uir/m14/stage2/tokenizers/s2_bilingual_12k.json` | `473,685` | `fbe3424c9418923896d1488cad9342a4c2ebc528eab921538b3022260c2c2a02` |
| `M15_5_DualMode-seed43.pt` | `training/nla/m23-uir/m15_5/checkpoints/M15_5_DualMode-seed43.pt` | `638,796` | `81b79a5ec2357f251b6dcf2a4318019079304e3f5468e55e5a4ffc71ac5e3264` |
| `M15.13` Modules A–D | `training/nla/m23-uir/m15_13/checkpoints/exp_module_{a,b,c,d}_*.pt` | `168,712` | Verified in `m15_16_1_phase1_audit.json` |
| `M15.14` Modules C–D | `training/nla/m23-uir/m15_14/checkpoints/exp_m14_module_{c,d}.pt` | `97,514` | Verified in `m15_16_1_phase1_audit.json` |
| `m15_14_heldout_80q.jsonl` | `training/nla/m23-uir/m15_14/data/m15_14_heldout_80q.jsonl` | `150,113` | `9cd7696592ac098f73227ea4f51c2df4422cc22835d6979addb921ee1fe7a8f1` |

## 3. Mandatory Preservation Rules to Prevent Future Loss
1. **Commit Immediately After Each Phase**: Never leave newly authored source code, YAML configs, or JSONL splits (`m15_16_train.jsonl`, `m15_16_dev_60q.jsonl`, sealed `m15_16_heldout_140q.jsonl`) only as untracked (`??`) files across turns. Verify `git ls-tree -r --name-only HEAD` explicitly before concluding a milestone or merging a PR.
2. **Verify PR File Lists Before Merging**: Always run `git diff --cached --name-only | grep <milestone>` before `git commit`, and `gh pr view <num> --json files` before `gh pr merge <num>`.
3. **Separate Heavy Intermediate Binaries from Git**: Keep intermediate optimizer `.pt` checkpoints (`> 50 MB`) ignored via `.gitignore` or published as versioned GitHub Releases (`gh release`), while committing all JSONL splits (`< 20 MB`), Python modules, YAML configs, and SHA-256 manifests directly in Git.
4. **Sealed Held-Out Verification Gate**: Any future restoration of `m15_16_heldout_140q.jsonl` MUST match SHA-256 `917fe9bc5bbb9de6bc04a565c5a470f0291922d2bea72281bcf0a52dc0be2fa7` byte-for-byte before M15.16.1 can proceed without re-sealing.
