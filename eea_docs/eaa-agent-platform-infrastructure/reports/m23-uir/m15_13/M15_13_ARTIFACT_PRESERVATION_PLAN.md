# NLA M15.13 Artifact Preservation & Recovery Plan

**Status**: Verified empirically on CPU (`reports/m23-uir/m15_13/phase1_preservation_check.json`).

---

## 1. Root Cause of the M15.10/M15.11 Snapshot Loss

- Workspace persistence caps cumulative turn-end patchset artifacts (untracked + modified files) at **`~128 MB`**.
- Currently surviving pre-M15.13 artifacts occupy **`72.71 MB` across `383` files** (`55.29 MB` remaining headroom), dominated by:
  - `m15_8/data/m15_8_train.jsonl`: `12.04 MB`
  - `m14/stage2/checkpoints/E5_MicroCoT-seed43.pt`: `10.72 MB`
  - `m13_rel/checkpoints/E5_CorefCombined-seed43.pt`: `6.39 MB`
  - `m13/checkpoints/E8_M13BiAttnFlash-seed43.pt`: `4.94 MB`
  - `m14/stage2/checkpoints/stage7_A3_adapter_replay_seed17.pt`: `4.21 MB`
  - `m15_1/artifacts/m15_1_answer_method_corpus.jsonl`: `3.25 MB`
  - `m15_6/data/m15_6_train.jsonl`: `2.74 MB`
  - `m13/checkpoints/E8_M13BiAttnCompact-seed29.pt`: `2.05 MB`
- When M15.10 + M15.11 added `~56 MB` of new model weights and verbose per-item trace JSONs, the cumulative patchset reached **`129.13 MB` (`> 128 MB`)**, causing container rollback to the `~72 MB` pre-M15.10 snapshot.

---

## 2. Preservation & Recovery Strategy

1. **Zero Uncontrolled Large Artifacts in Workspace Patchset**:
   - Do **not** store optimizer states inside inference/experimental `.pt` files (strip `optimizer_state` when saving frozen/experimental checkpoints; store `fp16`/`fp32` `model_state` + `meta` only).
   - Keep every M15.13 experimental checkpoint `< 2 MB` (and compress with `lzma` `.pt.xz` when archiving larger weights).
   - Keep JSON diagnostic reports structured and concise (aggregate metrics + representative traces rather than dumping multi-megabyte redundant token tensors).
2. **Verified Lossless `.pt -> .pt.xz -> .pt` Round-Trip Recovery (`m15_13_artifact_manager.py`)**:
   - Tested in `/tmp` without altering any frozen originals:
     - `M15_5_DualMode-seed43.pt`: `638,796 B -> 579,040 B` (`1.103x`), `orig_sha256 == recovered_sha256` (`True`).
     - `stage7_A3_adapter_replay_seed17.pt`: `4,415,629 B -> 4,056,900 B` (`1.088x`), `orig_sha256 == recovered_sha256` (`True`).
3. **Immutable Provenance & Manifest Hashing**:
   - Every checkpoint, tokenizer, dataset, evaluation script, and JSON report is registered with exact `sha256`, `bytes`, and parent backbone identity in `reports/m23-uir/m15_13/final_artifact_manifest.json`.
   - Frozen baselines (`A0`, `E5_MicroCoT`, `M15_5`, `M15_8` data) are **never overwritten or deleted**.
4. **Budget Guardrail for M15.13**:
   - Target total M15.13 additions (`training/nla/m23-uir/m15_13/` + `reports/m23-uir/m15_13/`): **`< 8 MB`**, maintaining **`> 45 MB` safety margin** under the `128 MB` cap.
   - For future GPU/TPU formal training (`M15.14`), store multi-seed `fp16` `.pt.xz` checkpoints externally (Git LFS / GitHub Release asset / cloud object store) and commit only lightweight SHA-256 manifests + evaluation scripts to the Git branch.
