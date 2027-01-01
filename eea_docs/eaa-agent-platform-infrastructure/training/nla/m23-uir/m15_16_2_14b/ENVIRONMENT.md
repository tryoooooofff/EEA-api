# Execution environment

- Current workspace source commit at start: `caa7ceb91632a90528e966305c68b80039df866a`.
- Session branch: `arena/eb2fd297-eea`; no branch switching or PR merge.
- Evaluation: CPython 3.11.2; PyTorch 2.2.2 (CUDA-linked distribution but CPU tensors only); NumPy 1.26.4; SentencePiece 0.2.3; two PyTorch CPU threads; float32.
- No training, optimizer update, model weight modification, GPU or 95M model was used in this mission.
- The main paired 256 language + 80 math + 16 generation-per-checkpoint inference and metric aggregation ran in 47.03 seconds, peak process RSS 546.81 MiB (`runtime.json`). This peak is the evaluator process, not a measured whole-mission system peak.
- A post-hoc secondary external-text NLL run and repeated inference/recovery checks are additional work; see `M15_16_2_14B_EXTERNAL_NLL.json` and `reproducibility_results.json`. No claim that the 47.03 seconds is total mission time.
- Inference repeated on all 256 original/adapted NLL examples yielded identical per-example sum losses, and four sampled greedy output token sequences per model matched exactly in this environment. This does not imply bitwise reproducibility on another hardware/software stack.
