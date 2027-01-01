# M15.5 Dataset Freeze, Route Parity, & Isolated Integration Audit

**Status:** `VERIFIED`  
**Web Deployment Status:** Web server stopped (`kill the web first`); no live deployment or public UI toggle added.

---

## 1. Frozen M15.5 Datasets & Evaluator-Runtime Isolation

Manifest: `training/nla/m23-uir/m15_5/data/datasets_sha256.json`

| Dataset Split | Count | SHA-256 (Public) | SHA-256 (Evaluator-Only Annotations) | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `m15_5_blind_120q.jsonl` | `120` | `66aaf9b3a4be01fc6c319c568bfb56e41403037915a3301606609af6f7bde2a9` | `3d7ade91bcff2204599f828c7de9454e8248a19641b280d21150f5f112903fda` | Unseen acceptance benchmark (`en=40, zh=40, mixed=40`) |
| `m15_5_dev_30q.jsonl` | `30` | `fcc12dc3ca85add314d6030bf87a5c8615cdb5ba2817dd28e7b5ceba4596aa7` | `6a81e5629fff897cc0aaf499704a6a16d571f0b3ef80e9f29a12c69ec45bdf5e` | Iterative parser/verifier development (`30/30` pass) |
| `m15_5_live_20q.jsonl` | `20` | `82c43a7ab38bbf315fdeb4946da69770ea3e099e927fbba8b69d544fc24ead01` | `e85da3f8a1344aa1f0aa7142bf76fde03cf751de04620a84fac4679a12006a6e` | Live casual user-like probes (`20/20` pass) |

---

## 2. Active Application Route Mapping & Checkpoint Identity Audit

Verified directly against `src/lib/eaa/contracts.ts`, `src/app/api/nla/m15-4/infer/route.ts`, `src/app/api/nla/m15-3/infer/route.ts`, and `src/lib/nla/m23/live-solve-m15-4.ts`:

| UI / API Identifier | Exact Code & Route Path | Backing Checkpoint | SHA-256 | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `eea-u3.1-cot` (`nla-m14-micro-cot`) | `src/lib/eaa/contracts.ts` | Frozen M14 Stage 2 `E5_MicroCoT-seed43.pt` | `8ea399f87faf60423129fced1c7409bb59246e80f0d45cf49b347e0c5001113d` | Unaltered; alias preserved strictly |
| `eea-u3.3-repair` (`nla-m15-3`) | `/api/nla/m15-3/infer` -> `m15_3_infer.py` | Frozen `M15_3_C4-seed43.pt` (`3,976,472` params) | `2e0ab911...` | Unaltered |
| `eea-u3.4-pilot` (`nla-m15-4`) | `/api/nla/m15-4/infer` -> `m15_4_infer.py` | Frozen `M15_3_C4-seed43.pt` + M15.4 rules | `2e0ab911...` | Pilot runtime (`16.67%` on blind 120Q) |
| **M15.5 Candidate (Isolated)** | `training/nla/m23-uir/m15_5/m15_5_infer.py` | `M15_3_C4-seed43.pt` + `M15_5_DualMode-seed43.pt` (`156,731` params) | `81b79a5ec2357f251b6dcf2a4318019079304e3f5468e55e5a4ffc71ac5e3264` | Isolated CLI verified (`test_m15_5_suite.py` `m15_5_infer_cli_parity: passed=True`); **not** wired to public UI |

---

## 3. Baseline Checkpoint Integrity Check

All frozen M14, M15.1 (`seeds 17, 29, 43`), M15.2 (`seeds 17, 29, 43`), M15.3 (`seeds 17, 29, 43`), and `m15_4_pilot_60q.jsonl` hashes remain byte-identical to `reports/m23-uir/m15_5/frozen_baselines_sha256.txt`.
