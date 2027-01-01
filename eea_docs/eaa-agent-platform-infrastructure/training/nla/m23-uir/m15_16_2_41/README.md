# m15_16_2_41 — v2 post-training

- `verify.py`: shared safe calculator + symbolic Verify + condition checks (single source of truth for data gen, eval and deployment).
- `gen_v2_data.py`: stage datasets (s1/s2/s3) with template-level train/dev split (dev = held-out style 3 phrasings).
- `train_v2.py`: full-param SFT, response-only loss via model(labels), max_len=448, truncation counters, greedy dev evaluation.
- `eval_v2.py`: greedy evaluation on one_round / round2 / confirm / replay rows.
