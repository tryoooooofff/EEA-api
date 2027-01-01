# Scoped Gen1 training experiments

The original authorization covered one Flash Gen1 MiniWorld behavior-cloning run, pre-registered in `experiments/flash-gen1-plan.json`. That run is complete: its best checkpoint reached 96.95% full-validation action accuracy, but independent task success averaged 88% versus 100% for the deterministic rule baseline; the held-out gate failed and no selected pointer was created. The checkpoint is exposed only as an opt-in experiment in the local Studio UI; no live deployment has occurred.

The operator separately authorized one local Pro Gen1 research run despite the failed Flash gate; its independent evaluation is complete. Run `pro-gen1-20261123T141832Z` selected epoch 15 at 97.31% full-validation action accuracy, but task success was 92% mean and 40% minimum group versus the 100% Rule-Based baseline. Its task gate failed and the frozen split stayed unopened. After a later explicit request, that best checkpoint is available only via the bundled `checkpoints/pro-gen1/experimental.json` pointer as an opt-in local MiniWorld policy; it is not default or production-approved. The request did not authorize additional training. Production deployment/promotion requires separate review, and Studio/API training remains disabled.

## Experiment artifacts and code
- `scripts/generate_first_gen.ts`: uses the repository's real `MiniWorld` and `nextWorldAction` implementations to generate development demonstrations, disjoint validation data, pre-training rule-based measurements, exact-observation deduplication, reserved-seed fingerprints and SHA256 manifests.
- `scripts/train_first_gen.py`: bounded NumPy MLP trainer. Flash uses `[200, 1024, 512, 518, 7]` (999,991 counted parameters); Pro uses `[200, 2048, 2048, 2048, 582, 7]` (10,000,951). Both enforce at most two BLAS/OpenMP threads, five hours, 300 epochs and accuracy-first full-validation checkpoint selection (loss breaks ties). A Pro run requires either qualifying Flash evidence or a matching explicit one-off authorization plan; Studio/API remains locked.
- `scripts/evaluate_first_gen.ts`: evaluates paired MiniWorld task outcomes against the rule baseline. It opens the public frozen split only when held-out task criteria pass. Pro results are written separately and never auto-selected; its later opt-in experimental inference pointer was created only after an explicit user request, not by evaluation.
- `src/lib/eaa/policy-model.ts`: checksum-verifying inference reader. It accepts a selected checkpoint or an explicitly marked `experimental.json` pointer. Flash and Pro pointers are experimental because their independent task-success gates failed; Pro inference is limited to opt-in MiniWorld runs.
- `requirements.txt`: training-only NumPy pin; it is not a Next.js runtime dependency.
- `src/lib/eaa/training.ts` and the Studio `train` action remain fail-closed. Training is performed only through an explicitly scoped local CLI.
- Gen1/Pro checkpoints, experiment IDs, evaluation records, and scopes remain isolated from the Gen2 pilot described next.

## Separate Flash Gen2 structured-tool pilot — completed, experimental only

This one-off experiment was pre-registered as `eaa-flash-gen2-typed-policy-20261122-01`; it is not a language-model run and does not expand Gen1/Pro scope. The model maps the explicit `eaa-gen2-task-v1` schema and 256 structured state features to eight finite tool/terminal action classes. TypeScript guards action preconditions and constructs tool arguments. It has no free-form language understanding, external search, code execution, or general writing capability.

- Dataset generator: `scripts/generate_gen2.ts`. Active generated dataset: `artifacts/flash-gen2-20261123-audited/` (ignored, reproducible); aggregate SHA-256 `a4d727ad3ebee6104a6e79e6ea8d4351b503da9ac22c9bb2b1586ab94d3bce75`. The manifest records split checksums, scenario-group/fingerprint audits and a checksum for the frozen teacher trajectories.
- Trainer: `scripts/train_gen2.py`; reads only development/validation, uses NumPy on CPU, two threads, a 900-second configured ceiling (plan maximum 1,800 seconds), and validation-only checkpoint selection. Run `flash-gen2-20261123T211705Z-audited` selected epoch 27 of 42 (99.7115% validation action accuracy; 99,720 parameters; SHA-256 `ca050cd8ab1433afbefb7863695ea22be3d6bc7ea4feb9d4c00a2c3e86ad2a9e`). The frozen files were not opened during training.
- Evaluator: `scripts/evaluate_gen2.ts`; opens the public frozen set only after training and replays the actual teacher and candidate through local preview tools and MiniWorld. The reviewed report is `experiments/flash-gen2-evaluation.json` (evaluator v2): 99.615% frozen action accuracy; 99.556% success among teacher-solvable tasks; 99.762% outcome fidelity; 100% valid tool calls; 60/60 unsupported and 60/60 ambiguous tasks handled correctly; QA fallback 30/30 workflows and 45/45 transitions.
- The pre-registered gate passed, with one disclosed failure: task `frozen-miniworld-0048` was solvable by the teacher but the model selected `finish_failure` before its first simulator action. The exact traces are included in `failureCases`; MiniWorld action accuracy is 99.47%. `checkpoints/flash-gen2/experimental.json` is an opt-in experimental pointer, not a production promotion. Rule-Based remains the default. Do not reuse this public frozen set to tune a new checkpoint; authorize a new experiment and freeze a new evaluation set first.

Reproduce the audited one-off artifacts (fresh repeated training requires fresh experiment authorization):

```sh
npx --yes tsx training/scripts/generate_gen2.ts \
  --output training/artifacts/flash-gen2-YYYYMMDD-audited --scenarios-per-family 60
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 BLIS_NUM_THREADS=2 \
  training/.venv/bin/python training/scripts/train_gen2.py \
  --data-dir training/artifacts/flash-gen2-YYYYMMDD-audited \
  --run-id flash-gen2-YYYYMMDDTHHMMSSZ --seed 42 --budget-seconds 900
npx --yes tsx training/scripts/evaluate_gen2.ts \
  --run-dir training/checkpoints/flash-gen2/flash-gen2-YYYYMMDDTHHMMSSZ \
  --data-dir training/artifacts/flash-gen2-YYYYMMDD-audited
```

## Reproduce the Flash run
From the EAA app directory, create an isolated venv and generate the pre-registered dataset:

```sh
python3 -m venv training/.venv
training/.venv/bin/pip install -r training/requirements.txt
npx --yes tsx training/scripts/generate_first_gen.ts --output training/artifacts/flash-gen1
```

Then run Flash with a unique run ID and no more than two BLAS/OpenMP threads:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 training/.venv/bin/python training/scripts/train_first_gen.py \
  --model flash --data-dir training/artifacts/flash-gen1 \
  --run-id flash-gen1-YYYYMMDDTHHMMSSZ --budget-seconds 18000
```

## Historical one-off Pro research run — completed
The archived run used a separate manifest/authorization scope and reused the exact checksummed Flash data bytes without modifying the original Flash artifact. Its plan was passed both as experiment plan and one-off authorization. The command below documents the completed run; it is **not** authorization to repeat training. Obtain fresh explicit authorization before any new run.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 training/.venv/bin/python training/scripts/train_first_gen.py \
  --model pro --data-dir training/artifacts/pro-gen1-RUN-ID \
  --experiment-plan training/experiments/pro-gen1-plan.json \
  --pro-authorization training/experiments/pro-gen1-plan.json \
  --run-id pro-gen1-RUN-ID --budget-seconds 18000 --max-epochs 300 --patience 20
```

After training, pass the experiment-scoped best checkpoint to `scripts/evaluate_first_gen.ts --model pro`. Pro evaluation is recorded in `training/experiments/pro-gen1-evaluation.json`; it does not create `selected.json` or make Pro available to the website.

Generated datasets, virtual environments, raw binary weights and per-epoch logs stay out of Git diffs (trained NLA `.pt` checkpoints are hosted on GitHub Releases and fetched via `training/nla/m23-uir/ensure_release_weights.py` rather than committed as Git blobs). Keep small plans, tokenizers, SHA-256 manifests, and reviewed result summaries versioned. Never feed validation/frozen records into training. Exact fingerprint overlap removal is not semantic deduplication. Gen1/Pro policies support MiniWorld actions only; Gen2 is a bounded typed-task/tool-selection experiment. None of these are general-purpose language models or general reasoning systems. The Gen1 and Gen2 experimental UI entries must retain their capability/failure warnings and leave the Rule-Based baseline as the default.
