# NLA M15.16.2.5 Restore & Clean-Directory CPU Verification

1. Clone or extract repository at the release commit, then download all Release assets from `NLA-M15.16.2.5-WorkingMemory-v1.0` into an empty directory `/tmp/verify_m15_16_2_5`:
   ```bash
   mkdir -p /tmp/verify_m15_16_2_5
   gh release download NLA-M15.16.2.5-WorkingMemory-v1.0 -D /tmp/verify_m15_16_2_5
   ```
2. Verify SHA-256 checksums of all downloaded assets (`SHA256SUMS`):
   ```bash
   cd /tmp/verify_m15_16_2_5 && sha256sum -c SHA256SUMS
   ```
   *(Note: `.private_labels/m15_16_2_5_{sealed_200,blind_160}_gold.jsonl` are restricted held-out evaluation labels excluded from public Git and public Release assets per `agent.md` Section 14.3.)*
3. Reproduce Zero-PyTorch Pure-NumPy 1-Core Edge Inference under strict `prlimit --as=256M --data=256M`:
   ```bash
   taskset -c 0 prlimit --as=268435456 --data=268435456 /tmp/venv_m15_16_2_5/bin/python \
     eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_5/m15_16_2_5_numpy_edge_infer.py --worker int8
   ```
4. Reproduce PyTorch CPU-Only `Dev120` + `ZhChallenge80` `Cand E_v2 s44` Evaluation:
   ```bash
   CUDA_VISIBLE_DEVICES="" /tmp/venv_m15_16_2_5/bin/python \
     eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_5/m15_16_2_5_phase7_multilingual_chinese.py
   ```
