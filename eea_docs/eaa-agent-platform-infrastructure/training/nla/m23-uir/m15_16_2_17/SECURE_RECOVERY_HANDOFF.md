# One user-controlled action: establish separate key custody and test recovery on a second device

**Not completed by this agent.** No secure-secret-manager connection or independent device is available. The `.local` key directory is excluded from workspace snapshots; losing it loses access. Do not delete it or report success based only on the existing same-machine test. The names below are paths, not key values. Never send a key, password, token, or recovery code in chat, logs, Git, or a Release.

One necessary user action is to use an **authorized confidential channel under your control** to move the existing key files into your own password manager / offline encrypted medium, and perform the following test on your independent computer. If you cannot securely access the sandbox's local files from that device, an authorized secret-manager connection or secure file-transfer method must first be supplied; this environment cannot invent one.

1. From a trusted interactive environment that can access the workspace, privately import these three **binary 32-byte files as separate file attachments** into your password manager, or copy them directly onto a user-controlled encrypted offline medium. Preserve names and permissions; do not display contents. Paths: `/home/user/EEA/.local/m15_16_2_16/keys/v15_historical_exposed.key`, `/home/user/EEA/.local/m15_16_2_16/keys/v16_blind_candidate.key`, `/home/user/EEA/.local/m15_16_2_17/keys/v17_candidate.key`. The historical v15/v16 materials remain exposed/provisional, not fresh blind data. Store no key in the private Git repository holding ciphertext.
2. On a genuinely separate device, authenticate to the private `tryoooooofff/EEA` repository by your existing authorized GitHub access and obtain the current branch. Confirm repository visibility remains private. Retrieve the three keys separately from your password manager/offline medium into a temporary directory readable only by you (`chmod 700` directory, `chmod 600` files). Install trusted `cryptography==45.0.7` and `sympy==1.14.0` in a private Python environment, or use an already trusted equivalent. Do not enter secrets into commands, environment variables, shell history or logs.
3. From the checked-out `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_17` directory, validate the new archive with the script below. The script authenticates AES-GCM, verifies the embedded original private SHA-256 manifest and schema, and prints only aggregate counts. Substitute the *local key file path*, not key material. It does **not** run model inference or print sealed questions/answers.

```sh
python3 verify_restricted.py \
  --cipher restricted_ciphertext/v17_candidate.aesgcm \
  --key "$HOME/private-restore/v17_candidate.key" \
  --sha256 8751e3ac80d6bc5f6aaf518a21ff3de11d70c36749d60e856dc82e1ce9191466 \
  --dev dev.jsonl
python3 verify_private_creator.py \
  --cipher restricted_ciphertext/v17_private_creator.aesgcm \
  --key "$HOME/private-restore/v17_candidate.key" \
  --sha256 1e2f4894c23bc6e7ca5e6cf0c1ed1b65f17eafb1e67fb1f558e58bbff72d24bd
```

4. From the sibling `m15_16_2_16` directory run both of these commands with your local key file paths. Each verifies ciphertext SHA, AES-GCM authentication, and every extracted internal file size/hash against the original encrypted manifest without printing sealed content:

```sh
python3 verify_sealed_archive.py --cipher restricted_ciphertext/v16_blind_candidate.aesgcm \
  --key "$HOME/private-restore/v16_blind_candidate.key" --group v16_blind_candidate \
  --sha256 8d526eb41ad90ecb1ad8a623b005805bfe28cb62479a871ab26e85c87760c098
python3 verify_sealed_archive.py --cipher restricted_ciphertext/v15_historical_exposed.aesgcm \
  --key "$HOME/private-restore/v15_historical_exposed.key" --group v15_historical_exposed \
  --sha256 87a5e808b4bd3a85821394c259a705fa0b9798690ed5e314411c59337be72b1b
```

Check cipher sizes as recorded in each manifest: v17 candidate 17,982 bytes, v17 private creator 7,012 bytes; v16 9,227; v15 12,344. Restrict restored files, then remove the temporary key copies using your device's approved secure procedure; retain the password-manager/offline originals.
5. Record only **device/environment independence, archive names, ciphertext hashes/sizes, pass/fail and private-manifest comparison results** in a non-secret attestation. Do not include key values or sealed text. Until these steps actually pass on the independent device, off-device custody and recovery remain unverified.
