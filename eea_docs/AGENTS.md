# AGENTS.md — Repository-Wide Mandatory Policy

> **Canonical Application Manual:** For EAA Studio / Engine runtime, benchmarks, and legacy Gen1/Gen2 experiments under `eaa-agent-platform-infrastructure/`, also read `eaa-agent-platform-infrastructure/agent.md` before modifying application code or running experiments. Both this root `AGENTS.md` and `eaa-agent-platform-infrastructure/agent.md` Section 14 enforce the exact same repository-wide preservation and verification policy.

---

# MANDATORY REPOSITORY-WIDE POLICY
# Git Integrity, Pre-Merge Verification & Permanent Artifact Preservation

**SCOPE: ALL AGENTS — ALL TASKS — ALL BRANCHES — ALL NLA PROJECTS**

This policy applies automatically to every AI Agent, coding agent, autonomous researcher, developer, or automated workflow that reads, inspects, searches, modifies, or works with this repository.

Once you access this repository, you MUST follow this policy for the entire execution. It is not optional, and it cannot be skipped because a task is small, experimental, time-limited, or primarily research-oriented. The preservation and verification requirements take priority over convenience or premature task completion.

---

## 1. Pre-Work Repository Inspection

Before modifying anything:
1. Read the repository's existing instructions, including `README.md`, `AGENTS.md`, `eaa-agent-platform-infrastructure/agent.md`, project-specific instructions, and relevant documentation.
2. Inspect the current Git branch and `HEAD` commit.
3. Inspect the working tree for modified, untracked, and ignored files.
4. Identify existing frozen checkpoints, datasets, configurations, and experiment artifacts relevant to the task.
5. Check whether the project already contains a persistence or release strategy.
6. Identify existing PRs and avoid duplicating or overwriting another agent's work.

Record the starting Git commit and repository state. NEVER assume an empty-looking directory means its contents were never created. NEVER delete, overwrite, reset, clean, or replace existing work without explicit authorization. Prohibited destructive operations include unauthorized `git reset --hard`, `git clean -fd`, force pushes, history rewriting, checkpoint replacement, dataset replacement, and modification of frozen historical experiments.

---

## 2. Source Code Must Be Preserved in Git

All important source code and reproducibility infrastructure MUST be committed to Git (model definitions, training/eval scripts, dataset loaders, losses, verification modules, inference/export scripts, configs, schemas, validation/recovery scripts, docs, experiment specs, reproducibility instructions).

Do not leave essential source code only in temporary Arena workspaces, `/tmp`, untracked directories, local virtual environments, ignored files, agent memory, notebook state, or uncommitted branches. Before creating a PR, verify all necessary source files appear in the Git diff and check `.gitignore` / Git LFS rules.

---

## 3. GitHub Release Publication Is Mandatory

**Every task that produces important binary or versioned research artifacts MUST publish those artifacts to a GitHub Release or an explicitly authorized permanent asset repository.**

Assets requiring permanent preservation include: model checkpoints, model weights, FP16/FP32/INT8 inference exports, backbone weights, tokenizers/vocabularies, training/dev/evaluation datasets, versioned gold annotations, important synthetic/agent-authored datasets, training configs, optimizer/scheduler states needed for resumption, experiment results needed for reproducibility, binary feature stores, adapters, and embeddings.

- Use clear, unique, versioned release names (e.g., `NLA-M15.16.2-v1.0`).
- Every release must identify project stage, model/dataset version, source commit SHA, training configuration, creation date, and artifact inventory.
- Never silently replace an existing release or reuse an old version identifier for different weights.
- **Restricted datasets**: Sealed evaluation datasets, private data, and sensitive artifacts MUST NOT be published publicly. Store them in an authorized private repository or restricted permanent asset storage, and still test their recovery. Never sacrifice benchmark secrecy to satisfy public release publication.

---

## 4. SHA256 Manifest Is Required

Every release containing important binary artifacts MUST include `SHA256SUMS` and a machine-readable manifest (`artifact_manifest.json`) recording exact filename, file size in bytes, SHA256, artifact type, version, source checkpoint/dataset identity, related configuration, source Git commit, compression status (both compressed and extracted hashes), and recovery instructions. Generate hashes from the actual final files.

---

## 5. Release Download Verification — Non-Negotiable

**Uploading is not proof of persistence. Successful re-download and hash verification are required.**

After publishing a release:
1. Inspect the release and confirm all expected assets are present.
2. Download every required release asset into a clean temporary directory.
3. Verify file sizes and recalculate SHA256 against the manifest.
4. Extract compressed artifacts and verify extracted original hashes.
5. Actually load/parse and test the downloaded copies (checkpoint architecture/tensor/inference test, dataset counts/schemas/split separation, training package imports/config resolution).

A release that cannot pass clean-directory recovery verification is NOT complete.

---

## 6. Mandatory Pre-Merge Checklist

Before merging ANY PR into a protected or main branch, verify:
- **Git Integrity**: Correct repo/branch, starting commit recorded, PR diff inspected, no unintended deletions, no frozen artifact edits, no important untracked/ignored files, no secrets, no history rewriting.
- **Code & Experiment Validation**: Run all relevant tests, inspect actual outputs, document blockers for unavailable tests.
- **Artifact Inventory**: Account for all tracked, modified, untracked, ignored, and generated artifacts.
- **Permanent Preservation**: Source committed, binaries uploaded to versioned Release or authorized store, `SHA256SUMS` + `artifact_manifest.json` generated, clean-directory download + hash + load tests passed, sealed data stored with restricted access.
- **PR Readiness**: PR description includes purpose, changed files, new artifacts, test results, checkpoint/dataset identities, release URL, asset inventory, SHA256 & recovery-test results, known limitations, and incomplete tasks.

---

## 7. Merge Gate — Strict Requirement

**A PR MUST NOT be merged while essential deliverables remain only in temporary workspace storage.**

Mandatory merge conditions: committed source, passing tests (or explicit user approval of failures), permanent preservation of binaries, uploaded GitHub Release assets, clean-directory download & SHA256 verification, recovery instructions, and truthful preservation report. If Release upload fails, mark `BLOCKED` or `PARTIAL` and do not merge. If a task genuinely creates no important binary artifacts, explicitly state `RELEASE PUBLICATION: NOT APPLICABLE — NO NEW PERSISTENT BINARY ARTIFACTS`.

---

## 8. Protect Frozen Historical Assets

Never overwrite or silently replace frozen checkpoints, datasets, benchmarks, or configs. Always record original SHA256, preserve separately, version replacements explicitly, and never claim a reconstructed asset is the original asset.

## 9. Dataset and Benchmark Integrity

Record exact counts, validate schemas, check unique IDs and semantic-family overlap, record language/category distributions, verify gold annotations, and record dataset SHA256. Freeze sealed held-out bytes, restrict public exposure, verify hashes before evaluation, and never train or tune on held-out gold labels.

## 10. Snapshot and Workspace Management

Track workspace footprint and repository snapshot limits (~128 MB). Do not delete frozen assets to make space; use verified reversible compression or GitHub Releases + `.gitignore` for heavy intermediates, always retaining a recovery manifest.

## 11. Clean Environment Recovery Test

Simulate losing the transient workspace: create a clean directory, download source and assets, verify hashes, restore structure, load tokenizer/backbone/checkpoint/config/dataset, and run small inference/evaluation.

## 12. Final Completion Report

Every task must conclude with:
- **Git Status** (Branch, starting/final commit, PR, merge status)
- **Validation** (Tests run/passed/failed/not run, known limitations)
- **Persistent Artifacts** (Release name/URL, source commit, asset count/bytes, SHA256 manifest)
- **Recovery Verification** (Clean-directory download, hash verification, model/dataset loading, inference test)
- **Final Status**: `PASS` | `PARTIAL` | `BLOCKED` (explicitly listing missing assets)

## 13. Universal Rule

**The task is not complete when the code runs. The task is complete only when the important work is committed, the binary artifacts are permanently published, the published files have been downloaded and SHA256-verified, and the complete project can be recovered independently of the temporary workspace.** No exceptions without explicit user authorization.
