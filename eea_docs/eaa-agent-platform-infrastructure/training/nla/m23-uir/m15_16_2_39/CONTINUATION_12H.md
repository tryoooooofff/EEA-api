# 95M continuation: +12 h cumulative follow-up (2026-12-20)

Cloud execution: GitHub Actions run `50569269713` on an `ubuntu-latest` hosted
runner (4 vCPU, 16 GB RAM, 14 GB SSD). The workflow
`.github/workflows/nla-resume-95m.yml` sparsely checks out only the training
tree, restores the archived step-62,781 checkpoint with SHA-256 verification,
and continues training in two blocks (`--seconds 39600`, then `--seconds 43200`;
note that this argument is the **cumulative** follow-up budget).

## Result

- Start checkpoint: global step **62,781**, 10,316 cumulative updates.
- End checkpoint: global step **71,723**, 19,258 cumulative updates
  (**+8,942 updates** in this continuation).
- Training time: **43,200.49 s** cumulative follow-up (+21,597.33 s in this
  continuation), 53,401.13 s total including the original 3 h stage.
- Final model SHA-256: `d77712c76d9bac7185562d6509e4180cf4c76cba95d070b01c94ff6d9fffe28f`
- Final AdamW SHA-256: `9db2a6f9096e365ac5c06ef216b2c4ca118b26413940fdcbb226ce22fd69079d`
- Peak RSS: 2,497 MiB. All 24 periodic checkpoints and both final checkpoints
  were written atomically; no sealed/final data was accessed and the full v38
  suite was not run.

## Limited development evaluation (same non-final sets as before)

| Evaluation | Metric | Before (step 62,781) | After (step 71,723) |
| --- | --- | --- | --- |
| v35 pilot dev (math) | `known_exact` | 11/16 | **14/16** |
| | `goal_exact` | 14/16 | 14/16 |
| | `plan_exact` | 14/16 | 14/16 |
| | valid tool | 16/16 | 16/16 |
| | expression result correct | 11/16 | **14/16** |
| | answer-only direct numeric | 0/16 | 0/16 |
| | feedback correct | 11/16 | **14/16** |
| v35 pilot dev (reading) | exact | 4/16 | 4/16 |
| v33 open `dev2` (math) | correct proxy | 5/12 | **6/12** |
| v33 open `dev2` (reading) | correct proxy | 3/8 | 3/8 |

The direct-answer failure mode persists despite 45% direct-target sampling.
These are small diagnostic samples; no synchronized 20M control arm exists, so
the deltas do not isolate a causal parameter-count effect.

## Artifacts

GitHub Actions artifacts of run `50569269713` (14-day retention):

- `nla95m-block-a`: checkpoint after the first 5 h block (model SHA
  `98dbb30a4c92b82905f79cfe2a11d756da703d48ea3bacbe41999f565a2b1359`).
- `nla95m-block-b`: final checkpoint (model + AdamW + RNG + `latest.json`).
- `nla95m-events-a`, `nla95m-results`: event logs and evaluation JSONs; copies
  of the final results are committed under `run/` in this branch.

To fetch the final checkpoint:

```bash
gh run download 50569269713 -R tryoooooofff/EEA -n nla95m-block-b -D /tmp/eea_parameter_scale_6h
```

The downloaded `latest.json` points to `/tmp/eea_parameter_scale_6h/large95m/...`
and can be used with `train_scale_6h.py --resume` after another SHA-256 check.
