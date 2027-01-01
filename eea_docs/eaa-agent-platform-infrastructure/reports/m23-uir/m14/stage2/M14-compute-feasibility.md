# M14 Stage 2 — Stage 1: Hardware, Network & Compute Feasibility Audit

**Audited At (UTC):** `2026-11-29T16:06:38Z`  
**Audit Script:** `training/nla/m23-uir/m14/stage2/stage1_compute_audit.py`  
**Machine-Readable Artifact:** `training/nla/m23-uir/m14/stage2/artifacts/stage1_compute_audit.json`  
**Benchmarked Implementation:** `training/nla/m23-uir/m14/stage2/bilingual_encoder.py` (`BilingualTransformerEncoder`)

---

## 1. Executive Feasibility Verdict

**VERDICT: `CPU_ONLY_CANNOT_COMPLETE_50M_TO_150M_PRETRAINING`**

This sandbox provides **0 GPUs**, **2 vCPUs (1 physical Intel Xeon core @ 2.60 GHz)**, **3.85 GiB RAM (0 swap)**, and **12.62 GiB free disk**. Real PyTorch forward + backward + AdamW step benchmarks prove that:
- Pretraining **`S2-12M`** (`12.56M` encoder / `16.61M` pretraining params, `V=12,288`) for `50M / 100M / 150M` tokens on this CPU requires **`10.4–12.3` / `20.9–24.7` / `31.3–37.0` continuous wall-clock hours** (`1,125–1,332 tok/s`).
- Pretraining **`S2-24M`** (`23.63M` encoder / `30.20M` pretraining params, `V=12,288`) for `50M / 100M / 150M` tokens requires **`15.8–19.3` / `31.5–38.6` / `47.3–57.8` continuous hours** (`720–882 tok/s`) and reaches **`3.26 GiB` peak RSS (`85%` of total 3.85 GiB RAM with zero swap)** at `seq_len=512, batch_size=4`.

Therefore, in strict compliance with Section 12 rules (never fabricate results, never report intended tokens as completed tokens, never substitute simulated runs for real training):
1. **What IS completed and verified locally in this sandbox:** Complete modular `S2-12M` and `S2-24M` encoder implementations, `12K` vs `24K` symbol-preserving bilingual tokenizers + E5 compatibility mapping + embedding warm-start, strictly license-audited GitHub open-corpus acquisition + dedup + frozen independent Stage 2 acceptance benchmark, **honestly labeled CPU pretraining pilots** on real corpus data, exact character-offset E5 representation bridge, controlled integration ablations (`A0–A4`, multi-seed `17, 29, 43`), full evaluation + 8-suite E5 regression + separate practical diagnostics, and GPU-ready training configs.
2. **What requires external GPU compute:** Full `50M–150M` token pretraining (estimated at **`0.16–0.93` GPU-hours** and **`$0.07–$0.33`** on a single modest cloud GPU such as RTX 4090 / L4 / T4 — see Section 5).

---

## 2. Live Sandbox Hardware & Software Inventory

| Resource | Measured Live Value |
|---|---|
| Operating System | `Linux-6.1.158+-x86_64-with-glibc2.36` |
| CPU Model | `Intel(R) Xeon(R) Processor @ 2.60GHz` (AVX-512 + AVX-512 VNNI) |
| Logical CPUs / PyTorch Threads | `2` vCPUs (1 physical core, 2 threads/core); `torch.set_num_threads(2)` |
| GPU / CUDA / MPS | **None** (`nvidia-smi` absent, `torch.cuda.is_available() = False`, `mps = False`) |
| System RAM / Available / Swap | `3.85 GiB` total / `3.25 GiB` available / `0.00 GiB` swap |
| Disk (`/home/user/EEA`) | `20.34 GiB` total / `12.62 GiB` free |
| Python / PyTorch / Tokenizers | `Python 3.11.2`, `torch 2.15.0+cu132`, `numpy 2.4.6`, `tokenizers 0.23.3`, `pytest 9.2.0` |

---

## 3. Outbound Network & HTTPS Egress Verification

Actual `HTTPS HEAD` requests were executed to verify real data/weight acquisition feasibility (TCP socket connect alone can pass through egress proxies before TLS termination):

| Host | Actual HTTPS Status | Result | Implication for Stage 3 & Stage 4 |
|---|---|---|---|
| `api.github.com` | `HTTP 200` | **Reachable** | Can verify exact SPDX repository licenses via GitHub API |
| `codeload.github.com` | `HTTP 200` | **Reachable** | Can fetch permissively licensed (MIT/Apache-2.0/BSD/CC0/Public Domain) ZH & EN text/doc corpora |
| `pypi.org` | `HTTP 200` | **Reachable** | Installed `tokenizers 0.23.3` for exact Rust BPE training |
| `huggingface.co` | `TLS/SSL EOF` | **Egress-Blocked** | Cannot download public Hugging Face checkpoints (`mBERT`, `XLM-R`, `RoBERTa-zh`) inside this sandbox |
| `dumps.wikimedia.org` | `TLS/SSL EOF` | **Egress-Blocked** | Cannot download Wikipedia XML dumps inside this sandbox; full external script/manifest provided |
| `www.gutenberg.org` | `TLS/SSL EOF` | **Egress-Blocked** | Cannot fetch Gutenberg mirrors directly inside this sandbox |

---

## 4. Measured CPU Forward + Backward + AdamW Throughput & Memory

Benchmarked directly on `BilingualTransformerEncoder` (`bilingual_encoder.py`, `batch_size=4`, 15% MLM masking, `AdamW`, gradient clipping `1.0`, `FP32`, `torch.set_num_threads(2)`):

| Model Variant | Encoder Params | Pretrain Params (w/ untied MLM) | `seq_len` | Avg Fwd (ms) | Avg Step (ms) | Measured Throughput (`tok/s`) | RSS After (MB) | Peak HWM (MB) | Est. CPU Hours (`50M` / `100M` / `150M` tok) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`S2-12M` (`V=12,288`)** | `12,564,160` | `16,611,968` | `128` | `170.6` | `390.7` | **`1,310.5`** | `1,250.5` | `1,274.6` | `10.6h / 21.2h / 31.8h` |
| **`S2-12M` (`V=12,288`)** | `12,564,160` | `16,611,968` | `256` | `380.9` | `768.9` | **`1,331.8`** | `1,531.4` | `1,685.5` | `10.4h / 20.9h / 31.3h` |
| **`S2-12M` (`V=12,288`)** | `12,564,160` | `16,611,968` | `512` | `982.6` | `1,819.9` | **`1,125.3`** | `2,363.6` | `2,688.9` | `12.3h / 24.7h / 37.0h` |
| **`S2-24M` (`V=12,288`)** | `23,633,408` | `30,200,832` | `128` | `238.1` | `593.1` | **`863.3`** | `2,049.3` | `2,688.9` | `16.1h / 32.2h / 48.3h` |
| **`S2-24M` (`V=12,288`)** | `23,633,408` | `30,200,832` | `256` | `521.4` | `1,161.4` | **`881.7`** | `2,049.5` | `2,688.9` | `15.8h / 31.5h / 47.3h` |
| **`S2-24M` (`V=12,288`)** | `23,633,408` | `30,200,832` | `512` | `1,457.4` | `2,843.1` | **`720.3`** | `2,756.0` | `3,257.8` | `19.3h / 38.6h / 57.8h` |
| **`S2-12M` (`V=24,576`)** | `16,496,320` | `24,488,576` | `128` | `194.3` | `486.0` | **`1,053.5`** | `2,320.1` | `3,257.8` | `13.2h / 26.4h / 39.6h` |
| **`S2-12M` (`V=24,576`)** | `16,496,320` | `24,488,576` | `256` | `441.9` | `977.8` | **`1,047.3`** | `2,320.0` | `3,257.8` | `13.3h / 26.5h / 39.8h` |

### Key Memory & Efficiency Observations
1. **`S2-12M` (`V=12,288`) is the optimal primary Stage 2 candidate for both CPU pilots and GPU efficiency:** It runs **51–56% faster** than `S2-24M` (`1,332` vs `882 tok/s` at `L=256`), uses **`~520–800 MB` less RSS**, and fits comfortably below the `3.85 GiB` RAM ceiling even at `seq_len=512`.
2. **Vocabulary cost of `24K` vs `12K`:** Doubling vocabulary from `12,288` to `24,576` adds `+7.88M` parameters (`+3.93M` input embeddings + `+3.94M` untied MLM head), cuts CPU step throughput by **`19.6%`** (`1,310 -> 1,054 tok/s`), and increases activation/gradient RAM by **`+1.07 GiB`** due to the `[B, T, 24576]` cross-entropy logit tensor.

---

## 5. Checkpoint Storage & External Single-GPU Pretraining Requirements

### 5.1 Checkpoint Storage Footprint

| Model | Encoder Inference (`FP32` / `BF16`) | Full Pretrain Weights (`FP32`) | Resumable Checkpoint (`Model + AdamW FP32`) | Disk Budget (5 Saved Checkpoints) |
|---|---|---|---|---|
| `S2-12M` (`V=12,288`) | `47.9 MB` / `24.0 MB` | `63.4 MB` | `190.1 MB` | `~0.95 GB` |
| `S2-24M` (`V=12,288`) | `90.2 MB` / `45.1 MB` | `115.2 MB` | `345.6 MB` | `~1.73 GB` |
| `S2-12M` (`V=24,576`) | `62.9 MB` / `31.5 MB` | `93.4 MB` | `280.3 MB` | `~1.40 GB` |

### 5.2 Analytical Single-GPU Requirements for Full `50M–150M` Token Pretraining

Estimates use the standard `6 * N * T` forward+backward FLOP count on `total_pretraining_params` (`N`), conservative MFU (`25%–35%`), AND an extra **`0.50×` small-model kernel-launch/softmax discount** so figures are deliberately conservative (not optimistic peak TFLOPS):

| Model | Target Single GPU | Conservative Throughput (`tok/s`) | `50M` Tokens (hr) | `100M` Tokens (hr) | `150M` Tokens (hr) | Est. Cloud Cost (`150M`, USD) |
|---|---|---:|---:|---:|---:|---:|
| `S2-12M` | NVIDIA T4 (`16 GB`, FP16) | `~81,500` | `0.17 h` | `0.34 h` | `0.51 h` | `~$0.18` |
| `S2-12M` | NVIDIA L4 (`24 GB`, BF16) | `~182,100` | `0.08 h` | `0.15 h` | `0.23 h` | `~$0.16` |
| `S2-12M` | NVIDIA RTX 4090 (`24 GB`, BF16) | `~264,900` | `0.05 h` | `0.10 h` | `0.16 h` | `~$0.07` |
| `S2-12M` | NVIDIA A100 (`80 GB`, BF16) | `~547,800` | `0.03 h` | `0.05 h` | `0.08 h` | `~$0.12` |
| `S2-24M` | NVIDIA T4 (`16 GB`, FP16) | `~44,800` | `0.31 h` | `0.62 h` | `0.93 h` | `~$0.33` |
| `S2-24M` | NVIDIA L4 (`24 GB`, BF16) | `~100,200` | `0.14 h` | `0.28 h` | `0.42 h` | `~$0.29` |
| `S2-24M` | NVIDIA RTX 4090 (`24 GB`, BF16) | `~145,700` | `0.10 h` | `0.19 h` | `0.29 h` | `~$0.13` |
| `S2-24M` | NVIDIA A100 (`80 GB`, BF16) | `~301,300` | `0.05 h` | `0.09 h` | `0.14 h` | `~$0.22` |

**Practical Engineering Takeaway:** Moving `S2-12M` or `S2-24M` to a single entry-level GPU (`T4`/`L4`/`4090`) delivers a **`60×–200×` speedup** over this sandbox CPU, reducing a 31–58 hour CPU job to **10–55 minutes** (`<$0.35`). Even adding realistic data-loading / evaluation overhead (`2×–3×`), a full `150M`-token run completes in **<2–3 hours** on one `L4`/`4090` with `<6 GB` VRAM (`batch_size=32, seq_len=512, BF16`).
