# m15_16_2_40 — 95M targeted repair SFT

Fixes the observed 95M failures (bare arithmetic collapses to a multiply template,
multi-step word problems miss conditions) by continuing training from the
step-71,723 checkpoint on a program-verified synthetic repair set.

- `gen_repair_data.py`: generates train/dev JSONL (bare arithmetic, 1-step and
  2-step word problems with distractors, IGCSE-lite topics, short reading QA).
- `train_repair.py`: full-parameter SFT on CPU (2 threads), lr 3e-6, batch 8,
  response-only loss, checkpoints every 1,000 updates, greedy dev eval.
- Run via GitHub Actions workflow `.github/workflows/repair-95m.yml`.
