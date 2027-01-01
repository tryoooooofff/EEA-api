# Flash v2 (m15_16_2_44): real word problems + tool-failure retry (30M)

- Data: Math23K / Ape210K / GSM8K train / ASDiv verified by exact Fraction calculator (65% ZH / 35% EN).
- Gold R1 format unchanged (C1..Cn / C0 distractors / Count / Goal / Plan / Expression / Verify / Type / Answer).
- R2 adds `Fix: <code>` from 8-9 tool-detected error classes + rewritten full answer; `Confirm: answer unchanged` on PASS.
- Pipeline: Stage A real-problem SFT (from flash-f2) -> Stage B retry SFT -> KV int8 ONNX export -> benchmark comparison vs Flash v1 -> gated dropdown replacement.
- Reproduce data: run `build_pool.py` then `gen_fv2_data.py` (raw datasets listed in `build_pool.py`).
