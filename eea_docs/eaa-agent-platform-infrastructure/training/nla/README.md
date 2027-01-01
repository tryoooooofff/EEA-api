# NLA (Token-Level Multilingual Agent) — Isolated Gate-1 Workspace

Experiment ID: `eaa-nla-gate1-20261124-01`

This track is strictly isolated from `flash-gen1`, `pro-gen1`, `flash-gen2`, `flash-gen2.1`, and `flash-gen2.2`.
- No existing frozen datasets, checkpoints, weights, or metrics from Gen1/Gen2/Gen2.1/Gen2.2 are touched or reused.
- Full M1–M4 training and large-scale data generation are **not** authorized until Gate-1A, Gate-1B, and Gate-1C each pass independent verification.

## Environment Reality & Weight Acquisition

The sandbox environment has `2` CPU cores, `3.85 GiB` RAM, `0` swap, ~`18 GiB` free disk, and a `128 MB` turn-end snapshot limit.
Direct outbound network access to `huggingface.co` is blocked by the sandbox allowlist (`github.com`, `codeload.github.com`, `api.github.com`, `registry.npmjs.org`, `pypi.org`, `files.pythonhosted.org` are permitted).

To run **Gate-1A** on authentic `intfloat/multilingual-e5-small` (or `bge-small-zh-v1.5` / `paraphrase-multilingual-MiniLM-L12-v2`) weights:
1. Export the FP32 ONNX model + `tokenizer.json` on a machine with HuggingFace access (for example using `optimum-cli export onnx --model intfloat/multilingual-e5-small --task feature-extraction <out_dir>`).
2. Place `model.onnx` (or `model_fp32.onnx`) and `tokenizer.json` inside `training/nla/artifacts/raw/<model-id>/` (or host the release archive on `github.com`).

## Gate-1A Workflow

1. Prepare Original vs. Pruned Vocabulary and FP32 vs. INT8 ONNX variants:
   ```bash
   ./training/.venv/bin/python training/nla/scripts/gate1a_prepare_onnx.py \
     --input-dir training/nla/artifacts/raw/multilingual-e5-small \
     --output-dir training/nla/artifacts/gate1a-e5-small
   ```
2. Run deployment, tokenization, quantization-diff, latency, and co-resident Next.js RSS benchmarks:
   ```bash
   ./training/.venv/bin/python training/nla/scripts/gate1a_benchmark.py \
     --bundle-dir training/nla/artifacts/gate1a-e5-small \
     --nextjs-url http://127.0.0.1:3000/api/health \
     --report training/nla/experiments/gate1a-e5-small-report.json
   ```

## Gate-1A Option B (INT8-only assets) — Result

Because the published asset repo only carries `model_int8.onnx`, Gate-1A ran as an **INT8-only comparison**
(`fp32BaselineAvailable: false`): original INT8 vs. EN+ZH-pruned INT8, co-resident with Next.js `:3000`.

| Metric | `orig-int8` | `pruned-int8` |
| --- | --- | --- |
| Total assets | `128.877 MiB` (over budget) | **`68.136 MiB`** (`within128MB: true`) |
| Cold start | `1,133.743 ms` | `326.556 ms` (`3.47x`) |
| p50 / p95 @ seq128 | `24.571 / 30.551 ms` | `20.465 / 21.499 ms` |
| Kernel `VmHWM` | `556.93 MiB` | `256.23 MiB` |
| Segmentation vs orig | — | `1.0` (`48/48`), `unkRate 0.0` |
| Hidden-state cosine vs orig | — | `1.0` mean/min, `maxAbsDiff 0.0` |

Report: `training/nla/experiments/gate1a-e5-small-int8-report.json`.
FP32-vs-INT8 quantization cosine is **still unverified** until an FP32 `model.onnx` is supplied.

## Gate-1B — Token-Level Representation Probes (frozen encoder)

`training/nla/scripts/gate1b_probes.py` trains closed-form ridge read-outs on top of the **frozen**
pruned-int8 encoder (zero weight updates) and scores them on three disjoint holdouts:

* `template` — different wording of the same relations
* `relation` — relations/directions never seen in training
* `composition` — two-clause utterances with single-clause training only

| Probe | template | relation | composition |
| --- | --- | --- | --- |
| Token role (macro-F1) | `0.8001` | `0.9707` | `0.8462` |
| Quantity span (F1) | `0.9957` | `1.0` | `0.9977` |
| Entity span (F1) | `0.7795` | `0.9222` | `0.9358` |
| Quantity value (exact / MAE) | `0.5948` / `0.4641` | `0.5462` / `0.499` | `0.5632` / `0.5038` |
| Directed relation (joint) | `0.9563` | **`0.0`** | `1.0` |
| Intent (accuracy) | `0.9563` | `0.0656` | `0.0` |

Verdict: local, mostly lexical structure transfers (spans stay ≥ `0.99` F1 and there is **no**
template-memorisation drop, `-0.0461` macro-F1 template→composition), but the frozen encoder plus
closed-form read-out **cannot extrapolate unseen relation directions or unseen intents**. The numeric
quantity read-out is far too noisy (`0.46–0.50` MAE) to be trusted for argument binding.

Report: `training/nla/experiments/gate1b-report.json`.

## Gate-1C — Program Assembler

`src/lib/nla/program-assembler.ts` turns a read-only encoder output (intent + spans + numbers) into a
bounded program of allowlisted tool calls and executes it through the existing `ToolRouter`:

```
intent -> tool route        calculator | file_reader | none      (allowlist-checked)
spans  -> arguments         bounded literal lexicon, no eval, no free-form generation
program-> ToolRouter         requiresReview: true, explicit permissions
errors -> states            needs_clarification | unsupported | missing_arguments |
                            invalid_arguments | tool_error | verification_failed | ok
repair -> bounded            at most one argument-shape correction, never result correction
```

Regenerate the frozen-model fixture and run the suite:

```bash
# run from eaa-agent-platform-infrastructure/
./training/.venv/bin/python training/nla/scripts/gate1c_encoder_predictions.py \
  --out tests/fixtures/nla-gate1c-encoder-outputs.json --audit-out /tmp/g1c-audit.json
npx tsx --test tests/nla-gate1c.test.ts
```

Measured on the 320 held-out frozen-model utterances: `314/320` assemble into an allowlisted program
(`98.1%`), intent routing `95.6%`, and **zero misbound argument lists** whenever the model routed
correctly. The `6` refusals are unbound numeric surfaces reported as `invalid_arguments` rather than
guessed.
