# M15.16R Restore Instructions

## 1. Current Verified Prerequisites (Ready on `main` `0ad4a40`)
To recreate the CPU verification environment and verify all `11 / 11` surviving prerequisites:
```bash
CUDA_VISIBLE_DEVICES="" python3 -m venv /tmp/venv_m15_16r
/tmp/venv_m15_16r/bin/pip install torch numpy tokenizers sympy scipy pyyaml
CUDA_VISIBLE_DEVICES="" /tmp/venv_m15_16r/bin/python \
  eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16r/m15_16r_verify_recovery.py
```

## 2. Minimum User Action Required to Recover Original M15.16
Because the original M15.16 directories (`training/nla/m23-uir/m15_16/` and `reports/m23-uir/m15_16/`) were never committed to PR #16 (`bf38e5d` / `0ad4a40`) and are absent from all accessible sandboxes and GitHub remotes:
1. Retrieve the original M15.16 files from the pre-merge Arena turn-1 workspace snapshot (or a user-local backup / archive if downloaded before sandbox rollover).
2. Verify `m15_16_heldout_140q.jsonl` byte identity before committing:
   ```bash
   sha256sum eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16/data/m15_16_heldout_140q.jsonl
   # Must equal: 917fe9bc5bbb9de6bc04a565c5a470f0291922d2bea72281bcf0a52dc0be2fa7
   ```
3. Commit the restored `m15_16/` source, configs, JSONL splits (`train`, `dev_60q`, sealed `heldout_140q`), and `reports/m23-uir/m15_16/` directly to Git (excluding any `>50 MB` intermediate `.pt` files) and verify with `git ls-tree -r --name-only HEAD | grep m15_16`.
4. If the original turn-1 Arena snapshot is permanently unreachable, explicitly authorize a clean rebuild milestone (`M15.16.2` / new sealed Held-out140 hash) rather than relabeling newly generated data with the old `917fe9bc...` identity.
