# NLA M15.16.2 CPU Engineering Validation & DDP Gloo Smoke Report

- **Resource Compliance**: `CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False` (`False`)
- **Formal GPU Training Run?**: **NO** (2x T4 & TPU strictly reserved for user formal training).

## 1. Backbone Strategy & Numerical Integrity Checks
| Mode | Total Params | Trainable Params | Sample Loss | Max Pad Diff |
|---|---:|---:|---:|---:|
| `frozen` | `19,482,109` | `2,870,141` | `30.7121` | `0.0` |
| `top2_unfrozen` | `19,482,109` | `5,336,701` | `31.0174` | `0.0` |
| `top3_unfrozen` | `19,482,109` | `6,569,661` | `30.989` | `0.0` |
| `adapter` | `19,560,621` | `2,948,653` | `30.7905` | `0.0` |
| `full` | `19,482,109` | `15,434,301` | `30.189` | `0.0` |

## 2. Pipeline, Resume & 2-Rank CPU Gloo DDP Smoke
- **Checkpoint Save & `--resume`**: `PASS` (resumed from step 2 and advanced to `global_step=2`).
- **2-Rank CPU Gloo DDP (`torchrun --nproc_per_node=2`)**: `PASS` (`world_size=2`, `elapsed=29.13s`).
- **FP16 Export & Reload**: `PASS` (`m15_16_2_cpu_pilot_fp16.pt`, `39,028,303` bytes).

## 3. CPU Pilot Reference Baseline (`120` rows / `16` steps, Dev60 `N=60`)
- **Dev60 Raw EM**: `0.0333` | **Verified EM**: `0.0333` | **Mean CPU Latency**: `14.94 ms`
- *(Expect low accuracy on a 16-step CPU smoke pilot prior to formal 20-epoch T4×2 training.)*
