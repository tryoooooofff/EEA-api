# 95M continuation checkpoint archive (step 71,723)

The final `expanded95m_direct6h` snapshot is at global step **71,723** after
**19,258 cumulative updates** from source step 52,465. This is
the active latest slot from the twelve-hour cloud continuation completed on
2026-12-20 by GitHub Actions run `50569269713`.

- Model: 381,555,698 bytes; SHA-256 `d77712c76d9bac7185562d6509e4180cf4c76cba95d070b01c94ff6d9fffe28f`.
- AdamW optimizer: 763,130,544 bytes; SHA-256 `9db2a6f9096e365ac5c06ef216b2c4ca118b26413940fdcbb226ce22fd69079d`.
- 26 ordered 45 MiB parts; the archive
  contains the active `slot0` model and optimizer named by the relative
  `latest.json`. No Git LFS and no public Release were used.

## Restore and verify

```bash
cd eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_39
python restore_checkpoint_71723.py --output /tmp/eea_parameter_scale_6h/large95m_71723
python verify_checkpoint.py --output /tmp/eea_parameter_scale_6h/large95m_71723
```

The restore command verifies every chunk and both reassembled hashes, and
refuses to overwrite existing checkpoint files. Use a fresh output directory.

## Continue training

```bash
EEA_SCALE6H_OUT=/tmp/eea_parameter_scale_6h/large95m_71723 \
  python train_scale_6h.py --resume --seconds 64800
```

`--seconds` is the cumulative follow-up budget, not a per-invocation increment.
The restored checkpoint has 43200.49 s recorded;
the value above adds another 21,600 s (six hours).
