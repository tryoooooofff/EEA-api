# M15.16R Recovery Source Investigation Audit

## 1. Sources Examined
| Source | Inspection Method | Result |
|---|---|---|
| **Local Workspace (`/home/user/EEA`)** | `find`, `ls -la`, `grep -rn` for `m15_16`, `ContextualSemanticNetV2`, and `917fe9bc...` | **0 M15.16 files found** (only M15.16.1 audit files from prior turn) |
| **System & Temp Directories (`/home/user`, `/tmp`, `/tmp/arena-workspace`, `/var/tmp`, `/mnt`, `/opt`)** | `ls -la`, `df -h`, `cat /tmp/arena-workspace/coding-numstat.txt` | **0 M15.16 files or `/tmp/venv_m15_16` venv found** |
| **Local Git Internals (`.git`)** | `git fsck --unreachable --dangling` (`99` unreachable objects), `.git/logs/HEAD`, `.git/refs/*` | Inspected all `5` matching blobs (`944b71ee`, `1c4cb14b`, `43af0996`, `7c11cfb6`, `f3d2b50f`): all belong to M15.16.1 audit, **0 M15.16 objects** |
| **GitHub `tryoooooofff/EEA` Commits & PR #16** | `gh pr view 16 --json files`, `gh api repos/tryoooooofff/EEA/commits`, `gh api repos/tryoooooofff/EEA/branches` | PR #16 (`bf38e5d` -> `0ad4a40`) has `"m15_16_files": []`; `main`, `arena/ae3c428d-eea`, and `arena/91c46c16-eea` contain **0 M15.16 files** |
| **GitHub `tryoooooofff/EEA` Releases & Tags** | `gh release list`, `gh api repos/tryoooooofff/EEA/tags` | Only `m14-stage2-kaggle-14m` (`4f14e06`) exists |
| **GitHub `tryoooooofff/nla-model-assets`** | `gh api repos/tryoooooofff/nla-model-assets/git/trees/d7841a5?recursive=1`, `gh release list` | Contains only M10.2 `encoder-v1/model_int8.onnx.part*` and tokenizer files |
| **GitHub User Activity & Other Repos** | `gh repo list tryoooooofff`, `gh api users/tryoooooofff/events` | No M15.16 backup repo, gist (`Resource not accessible by integration`), or push event found |

## 2. Exact Root Cause of M15.16 Loss
In the prior `arena/ae3c428d-eea` session:
1. M15.16 files (`training/nla/m23-uir/m15_16/` and `reports/m23-uir/m15_16/`) existed only as untracked (`??`) working-tree files at the end of turn 1.
2. When the container rolled over to a fresh sandbox before turn 2 (`"update and merge the PR"`), those untracked directories were no longer present on disk when `git add -A && git commit` created `bf38e5d`, so PR #16 merged `m15`–`m15_14` + `.gitignore` into `0ad4a40` with **zero** `m15_16` files.

## 3. Unavailable Sources Requiring User Action
- **Original Arena Turn-1 Sandbox Snapshot / Pre-Merge Container Overlay** (before `bf38e5d` / `0ad4a40`), or any **user-local download / backup** of the `m15_16/` and `reports/m23-uir/m15_16/` directories, cannot be accessed from inside this fresh E2B container.
- Restoring those exact original bytes is required to recover `m15_16_heldout_140q.jsonl` with SHA-256 `917fe9bc5bbb9de6bc04a565c5a470f0291922d2bea72281bcf0a52dc0be2fa7`.
