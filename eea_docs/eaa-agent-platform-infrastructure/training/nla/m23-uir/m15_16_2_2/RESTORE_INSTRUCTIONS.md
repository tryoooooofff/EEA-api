# NLA M15.16.2.2 Clean Recovery & Verification Instructions

1. Download release archive into a clean directory:
   `gh release download NLA-M15.16.2.2-Directional-v1.0 --archive=tar.gz`
2. Extract & verify checksums:
   `sha256sum -c eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_2/SHA256SUMS`
3. Run CPU pooling verification test (`CUDA_VISIBLE_DEVICES=""`):
   Load `checkpoints/pooling_exp8_joint_full_G2_antisym_direct.pt` and evaluate on `data/foundation_direction_dev_80pairs.jsonl`.
