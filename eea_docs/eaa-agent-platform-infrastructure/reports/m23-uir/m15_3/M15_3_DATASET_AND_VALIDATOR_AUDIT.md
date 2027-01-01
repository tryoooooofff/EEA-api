# M15.3 Dataset & Independent Validator Audit (`M15_3_DATASET_AND_VALIDATOR_AUDIT.md`)

**Status**: `VERIFIED` (100% independently validated by `m15_3_validator.py`; `0` invalid records; `0` overlap across splits).

---

## 1. Independent Validation Architecture (`m15_3_validator.py`)

To prevent circular validation ("generator validating itself with the same logic"), `m15_3_validator.py` uses a completely standalone AST/stack evaluator (`eval_plan_independently`) and independent grounding via `encode_m15_rel`:
1. Verifies `token_length <= 512` (`overflow == False`).
2. Executes `gold_think` independently and confirms exact match with `gold_outputs[0]` (within `1e-3` relative tolerance) or valid `abstain` for `requires_clarification=True`.
3. Validates `err_step_expected` (`0..7`), `err_type_expected` (`0..16`), and for step-level plan-diff items (`1 < err_step <= 6`) verifies prefix steps `1..(err_step-1)` match `gold_think` verbatim.
4. Enforces zero text overlap against `m15_3_unseen_200q.jsonl`, `m15_2_unseen_200q.jsonl`, `m15_1_unseen_200q.jsonl`, `m15_2_dev.jsonl`, `m15_1_dev.jsonl`, and `m15_unseen_40q.json`.

**Real Bugs Caught by Independent Validation During Construction**:
- **Percent Grounding Bug**: `encode_m15_rel` already normalizes `"10%"` and `"10 percent"` to `0.10`, so `percent_of <num_1> <num_0>` double-divided by `100`. Fixed so `multiply` is the valid gold op on `%`-normalized values and `percent_of` / unscaled subtract represents `PERCENT_SCALE_ERROR`.
- **Word-Number Shift Bug**: `"three shifts"` grounded `"three"` as `<num_0>=3`, shifting subsequent operands by +1. Replaced with `"shifts A, B, and C"`.
- **Unary-Minus Grounding Bug**: `"minus 13"` grounded as `-13`, turning `subtract <res_1> <num_7>` into `+13`. Replaced with `"after removing 13"`.

---

## 2. Corpus Statistics

### A. Balanced Training & Dev Corpora (`m15_3_data.py`)
| Split | Total | Validated | Invalid Skipped | Leakage | `>=5` Entities | Multi-Step (`>=3`) | Error Classes Covered |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`m15_3_train_trajectories.jsonl`** | `3,560` | `3,560` (`100%`) | `0` (`803` filtered at gen) | `0` | `754` | `1,272` | **`17 / 17`** (`200` each `1..16`, `360` `NONE_VALID`) |
| **`m15_3_dev.jsonl`** | `356` | `356` (`100%`) | `0` | `0` | — | — | **`17 / 17`** (`20` each `1..16`, `36` `NONE_VALID`) |

Step distribution in `m15_3_train_trajectories.jsonl`:
- `step 0 (NONE_VALID)`: `360` | `step 1`: `1,296` | `step 2`: `626` | `step 3`: `566` | `step 4`: `248` | `step 5`: `64` | `step 7 (global/clar)`: `400`

### B. Independent Frozen Evaluation Suite (`m15_3_unseen_200q.jsonl`)
- **SHA-256 Pin** (`m15_3_unseen_200q_sha256.json`): `3c6517481fb25bd6c0fd6a4f891a5df9b943a2e58f6763c6d7b0d3c9828dd8d2`
- **Disjointness**: Built with disjoint seed (`20261128`), disjoint domains (`observatory`, `harbor`, `orchard`, `foundry`, `marina`, `vineyard`, `museum`, `airfield`), and disjoint entity names (`Liam..Vera`, `沈安..宋宁`).
- **Category Breakdown (`N = 200`)**:
  - `loc_earliest_step`: `35`
  - `error_type_diag`: `25`
  - `minimal_repair_dep`: `35`
  - `exec_feedback_recovery`: `40`
  - `entities_ge_5`: `30`
  - `retention_clarification`: `20`
  - `lang_relational_contrast`: `15`
- **Aggregate Invariants**:
  - Multi-step (`>= 3` steps): **`131`** (`>= 40` required)
  - `>= 5` entities: **`68`** (`>= 30` required)
  - Real execution feedback observations: **`40`** (`>= 30` required)
  - Retention & clarification: **`20`** (`>= 20` required)
  - Error taxonomy classes represented: **`17 / 17`**
  - Independent validation pass rate: **`200 / 200 (100%)`**
