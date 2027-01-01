# NLA M15.16.2.7 — Long-Context Recurrent Edge Architecture Final Report

- **Release:** `NLA-M15.16.2.7-LongContextEdge-v1.0`
- **Generated (UTC):** `2026-12-08T16:33:21Z`
- **Substantive CPU Compute Logged:** `364.88 min` (`21893.1s` across `32` logged experiments; target `360–420 min`)
- **Protected Assets:** `Held-out140` (`0ed79e6eb304c876...`) & historical `SHA256SUMS` (`31/37/66/46`) intact.

## Executive Summary

M15.16.2.7 solves the fundamental `S2-12M` quadratic memory bottleneck—where unchunked Pure-NumPy INT8 OOMs under `256 MB` at `T>=1024` and `512 MB` at `T>=2048`—via a **Boundary-Aware Chunked Streaming Encoder (`c=512`) + Learned/Hybrid EvidenceStore + Bounded Working Memory (`2.1 KB` vs `4.40 MB` raw history = `2,059×` less RAM) + Selective Re-Encoding Recurrent Controller (`Arch E`)**.

### Headline Empirical Outcomes
- **Zero-Leakage Multilingual Long-Context Benchmark (`LongContext680` + `32K` Stress):** `680` examples (`200` train, `120` dev, `200` sealed, `160` blind; `280–14,724` tokens) + `8` `32K`-token stress tests (`31,953` mean tokens), `0` text/entity/frame overlaps, `25%` (`170/680`) annotation audit with `0` errors.
- **Chinese-Rebalanced Controller (`zh_rebal`, 3-Seed Frozen Evaluation):** Improves `Dev120` neural F1 from `0.7837` to `0.8080` (`s44` `0.8326`), **`Sealed200` neural from `0.1450 EM / 0.8029 F1` to `0.2383 EM / 0.8380 F1`** (`hybrid` **`0.2583 / 0.8465`**), and **`Blind160` neural to `0.1396 EM / 0.8065 F1`** with near-exact cross-lingual parity (`en=0.7956, zh=0.7974, mixed=0.7944`).
- **100% Pure-NumPy `256 MB` 1-Core Edge Coverage (`480/480` Held-Out Examples + `32K` + `240x` Soak):**
  - `Dev120` (`s44 zh_rebal`): INT8 `VmHWM=152.02 MB`, `F1=0.8326`; INT4 `VmHWM=152.52 MB`, `F1=0.8336`.
  - `Sealed200` (`n=200`): INT4 `VmHWM=153.52 MB`, `F1=0.8347`; INT8 streaming `VmHWM=107.71 MB`, `F1=0.8370`.
  - `Blind160` (`n=160`): INT4 `VmHWM=152.73 MB`, `F1=0.8009`; INT8 streaming `VmHWM=106.87 MB`, `F1=0.7973`.
  - `32K` Stress (`n=8`, `31.9K` toks): INT8 `VmHWM=150.72 MB`, `F1=0.7783`; INT4 `VmHWM=150.68 MB`, `F1=0.7748`.
  - `240`-Doc Leak-Free Soak: INT4 cached `VmHWM=152.54 MB` (`256 MB` OK); INT8 streaming `VmHWM=105.94 MB` (`256 MB` OK, `rss_delta=-9.29 MB`).
- **Target `0.1B` (`100.05M`) Architecture Proxy (`RESOURCE SIMULATION PROXY — ZERO SEMANTIC CLAIMS`):** Proved flat `O(1)` memory across real `4K` (`VmHWM=151.49 MB`) and `8K` (`VmHWM=151.28 MB`) INT4 streams inside `256 MB`, while INT8 requires `>=384 MB` (`VmHWM=175.59 MB`).

## Companion Detailed Reports (10-Report Suite)
- `M15_16_2_7_BASELINE_AND_ASSET_AUDIT.md`
- `M15_16_2_7_LONG_CONTEXT_SCALING.md`
- `M15_16_2_7_MEMORY_AND_RETRIEVAL.md`
- `M15_16_2_7_RECURRENT_EXPERIMENTS.md`
- `M15_16_2_7_CHINESE_DIAGNOSIS.md`
- `M15_16_2_7_FAILURE_AND_TAXONOMY.md`
- `M15_16_2_7_EDGE_VALIDATION.md`
- `M15_16_2_7_01B_ARCHITECTURE_SPEC.md`
- `M15_16_2_7_PROGRESS.md`
- `M15_16_2_7_FINAL_REPORT.md` (this report)

## 20 Technical Handoff Questions & Answers

1. **Q: Where does unchunked `S2-12M` fail on 256/512 MB edge devices?**  
   A: Under Pure-NumPy INT8 (`1` core), unchunked `S2-12M` OOMs at `T>=1024` under `256 MB` (`prlimit --as`) and at `T>=2048` under `512 MB` (`T=4096` crashes on both).
2. **Q: Why does `chunk_size=512` beat `256`, `1024`, and `2048`?**  
   A: At `c=512`, boundary-aware chunking minimizes encoding latency (`1532 ms` vs `2371 ms` at `256`, `1814 ms` at `1024`, `2641 ms` at `2048`), keeps traced peak at `3.53 MB`, achieves `0` entity splits and `1.0000` retention.
3. **Q: What happens when chunk line overlap varies from `0` to `3` lines (`D1`)?**  
   A: `overlap=1` balances boundary safety with `13.72` chunks (`1443 ms`); `overlap=3` balloons chunks to `30.65` (`3334 ms`) for only `+0.0029` F1 (`0.8234 -> 0.8263`).
4. **Q: How much memory does bounded Working Memory save over caching full hidden states?**  
   A: `5_bounded_wm_plus_ev` uses `2,138.1 B` (`budget_256`) vs `4,403,469.7 B` (`4.40 MB`) for `2_unbounded_full_history`—a **`2,059×` RAM reduction** with identical `0.7837` 3-seed F1.
5. **Q: Can a latent recurrent vector alone solve long-context grounding without explicit `EvidenceStore`?**  
   A: No. `4_latent_state_only` collapses to `0.4431 F1 / 0.0167 EM` vs `0.7837 F1 / 0.1111 EM` for `5_bounded_wm_plus_ev`.
6. **Q: Why does recency-only retrieval fail in `16K` adversarial needle tests (`D2`)?**  
   A: `1_recency` gets `0.0000 R@3` (`0.0208 F1`) on `early_16k`, `middle_16k`, and `near_miss_op_middle_16k`, whereas `5_learned` & `7_hybrid` reach `1.0000 R@3` (`0.8338 F1`) and `0.9792 R@3` (`0.8325 F1`) on `[DEV-XXXX-ALT]` near-miss distractors.
7. **Q: Which retrieval `top_k` and snippet `max_len` saturate accuracy (`D2`)?**  
   A: `top_k=4` (`0.8080 F1`, vs `top_k=6` `0.8081`) and `max_len=192` (`0.8080 F1`, identical to `224`/`320`) saturate long-context grounding.
8. **Q: Why is selective `S2-12M` re-encoding of retrieved snippets (`Arch E`) necessary?**  
   A: `Arch_C_chunked_wm_no_reencode` scores `0.1817 F1`; `Arch_D_explicit_only` reaches `0.7742 F1`; `Arch_E` reaches `0.8046 F1` (`Dev120 s44`) by fusing latent recurrent refinement with re-encoded focused evidence.
9. **Q: Why did multi-step recurrence collapse beyond `d=4` initially, and what fixed it (`D3`)?**  
   A: Un-damped (`alpha=0.35, decay=1.0`) residual updates compounded to `0.3386 F1` (`98.3%` oscillation) at `d=32`. Damping (`alpha=0.08, decay=0.75`) holds `d=32` flat at **`0.8118 F1` (`0.28%` oscillation)**.
10. **Q: What is the adaptive halting Pareto sweet spot (`D3`)?**  
    A: `(tau_stop=0.55, tau_verify=0.45)` at `max_iters=8` achieves `0.8114 F1 / 0.1694 EM` in `1.96` mean iters (`12.4 ms` controller latency).
11. **Q: Why did Chinese lag English initially, and how did `zh_rebal` close the gap (`D1`/`D5`)?**  
    A: `S2-12M`'s `12K` tokenizer has `5.01%` byte-fallback on `zh` vs `2.31%` on `en`. Up-weighting `zh` loss `2.2×` for 26 epochs raised `Sealed200` neural F1 from `0.8029` to `0.8380` (`EM 0.1450 -> 0.2383`) and equalized `Blind160` cross-lingual F1 (`en=0.7956, zh=0.7974, mixed=0.7944`).
12. **Q: What is the #1 remaining per-role accuracy bottleneck (`D5.2`)?**  
    A: `predicate` exact match (`36.88–52.50%`), whereas `status` (`99.17–100%`), `polarity` (`100%`), `theme` (`70–78.75%`), `destination` (`73.12–85%`), and `source` (`61.67–64%`) are already strong.
13. **Q: How is the `ORACLE DIAGNOSTIC` track separated from real model tracks?**  
    A: `neural_only` (zero regex), `det_only`, `hybrid`, and `ORACLE DIAGNOSTIC — NOT A MODEL ACHIEVEMENT` (gold `target_chunk_ids`) are evaluated in separate loops and separate report rows.
14. **Q: Why did `240`-pass cached INT8 soak fail `256 MB --as`, and how was it solved (`D4A`/`D4B`)?**  
    A: Caching FP32 dequantized weights (`~70 MB`) plus glibc/OpenBLAS arena pushed virtual `VmSize` over `256 MB --as`. INT8 streaming (`cache_dequant=False`) passed `256 MB` at `VmHWM=105.94 MB` (`rss_delta=-9.29 MB`), while INT8 cached passed `384 MB` (`VmHWM=152.63 MB`).
15. **Q: Do all `480` held-out examples (`Dev120 + Sealed200 + Blind160`) pass Pure-NumPy `256 MB` 1-core execution?**  
    A: Yes—`100%` (`480/480`) passed in both INT4 (`VmHWM <= 153.52 MB`) and INT8 (`cached` on `Dev120` at `<=152.5 MB`, `streaming` on `Sealed200`/`Blind160` at `<=107.1 MB`) with `real_torch_loaded=False`.
16. **Q: Does Pure-NumPy `256 MB` execution survive `32K`-token documents?**  
    A: Yes—on `long_stress_32k_8.jsonl` (`31,953` mean tokens), `zh_rebal s44` passed at `VmHWM=150.72 MB` (`INT8`, `0.7783 F1`) and `150.68 MB` (`INT4`, `0.7748 F1`).
17. **Q: What is the FP16 vs INT8 vs INT4 quantization trade-off?**  
    A: Bundle sizes shrink `30.09 MB (FP16) -> 19.17 MB (INT8) -> 13.45 MB (INT4)`; `24`-sample parity shows `1.0000 / 1.0000` span/status agreement for INT8 (`0.0623` max logit diff) and `0.9000 / 1.0000` for INT4 (`1.2448` diff), with full-split F1 within `±0.006`.
18. **Q: Does `0.1B` (`100.05M`) streaming actually maintain `O(1)` memory across `4K` and `8K` tokens (`D6A`)?**  
    A: Yes (as a `RESOURCE SIMULATION PROXY — ZERO SEMANTIC CLAIMS`): INT4 `c=256` `VmHWM` is `151.49 MB` at `4K` (`16` chunks) and `151.28 MB` at `8K` (`32` chunks); INT8 `c=256` under `384 MB` is `174.45 MB` (`4K`) vs `175.59 MB` (`8K`).
19. **Q: What hardware upgrade is required to train & deploy real `NLA Edge 0.1B` next?**  
    A: Train an expanded `V=24,000` (`d=640, L=16`) bilingual encoder on GPU to eliminate the `5.01%` Chinese byte-fallback, and ship SIMD INT4/INT8 matmul kernels so `16K` latency drops from `~52s` (pure scalar/NumPy) to interactive speed.
20. **Q: How can a reviewer reproduce and verify the exact release cleanly?**  
    A: Check out `NLA-M15.16.2.7-LongContextEdge-v1.0` via `git archive`, verify `sha256sum -c eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_7/SHA256SUMS`, and run `m15_16_2_7_numpy_edge.py --worker` on `m15_16_2_7_edge_zh_rebal_int4_s44.npz` under `taskset -c 0 prlimit --as=268435456`.
