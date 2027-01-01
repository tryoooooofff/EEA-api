# NLA M15.13 Phase 2 — Semantic Failure Reproduction & Fine-Grained Diagnosis

**Source Telemetry**: `reports/m23-uir/m15_13/phase2_failure_diagnosis.json` & `reports/m23-uir/m15_12/failure_taxonomy.json`  
**Evaluated Benchmarks**: `m15_8_dev_80q` (`80`) + `m15_8_blind_250q` (`250`) = `330` annotated items + `m15_8_contrastive_pairs` (`400` pairs / `800` items).

---

## 1. Numeric-Role Contamination Breakdown

Non-value numbers contaminate tool operands at extreme rates across BOTH deterministic (`M15_5`) and neural (`A0`) baselines:

| Span Role | Items with Role | `M15_5` Leak Rate | `A0` Leak Rate |
|---|---:|---:|---:|
| `QUESTION_INDEX` | `9` | **`100.00%`** (`9/9`) | **`100.00%`** (`9/9`) |
| `ENTITY_ID` | `37` | **`81.08%`** (`30/37`) | **`94.59%`** (`35/37`) |
| `DATE_OR_TIME` | `16` | `68.75%` (`11/16`) | `50.00%` (`8/16`) |
| `DISTRACTOR` | `39` | `61.54%` (`24/39`) | `33.33%` (`13/39`) |
| `INSTRUCTION_INDEX` | `15` | `0.00%` (`0/15`) | `66.67%` (`10/15`) |

- **Root Cause**: Neither `A0` (pooled encoder + sequence-level operand index heads) nor `M15_5` (regex number extraction) assigns typed span roles before binding operands. Consequently, entity IDs (`Node 1`, `第 2 组`), question prefixes (`Q3:`), and time expressions (`before 9am`) are treated as arithmetic quantities.

---

## 2. Entity Identity & Multi-Entity Coreference (`0/38` Success)

- Both `M15_5` and `A0` achieve **`0/38 (0.00%)`** on `multi_entity_coreference` across `dev_80q + blind_250q`, and **`0/100 (0.00%)`** pair accuracy on `m15_8_contrastive_pairs.entity_binding` (`A0` sensitivity = `0.0500`, meaning `95%` of minimal entity-swap pairs fail to update `A0`'s answer appropriately).
- Three distinct failure mechanisms occur:
  1. **Pronoun/Alias Collapse**: Cross-sentence references (`"乙仓库比它多 30 吨，丙仓库是甲、乙平均值的两倍"`) fail to resolve `"它"` or entity aliases to intermediate results (`@res_k`).
  2. **Entity-Quantity Conflation**: Entity identifiers (`Server 1`, `Node 2`) are bound as operands instead of entity keys.
  3. **Cross-Entity Variable Leakage**: Subsequent goals reuse operands from an earlier entity (`m158_d_011`: computing square perimeter `28`, then using `7*7=49` instead of the rectangle's `12*5=60`).

---

## 3. Operator, Relationship Direction & Condition Failures

- **Conditionals (`34` occurrences across `330` items)**: `M15_5` scores `2/34` (`5.88%`) overall (`IF_EQ=0/4`, `IF_GE=0/5`, `IF_LE=0/4`, `IF_NE=0/4`, `IF_GT=1/12`, `IF_LT=1/5`), and `0/100` (`sensitivity = 0.000`) on `m15_8_contrastive_pairs.cond_polarity`.
- **Asymmetric Operators & Implicit Constants**: Passive voice (`"45 apples were sold by a store that originally had 120..."`) causes `M15_5` to subtract in surface order (`45 - 120 = -75`), while implicit Chinese/English multipliers (`翻倍`, `twice`, `half`) are dropped or misbound.

---

## 4. Goal Omissions, Language & Task Complexity Effects

| Dimension | Bucket | `n` | `M15_5` Acc | `A0` Acc | `M15_5` Goal Omission Rate |
|---|---|---:|---:|---:|---:|
| **Language** | `en` | `116` | `0.1552` | `0.1034` | — |
| | `mixed` | `101` | `0.0990` | `0.0495` | — |
| | `zh` | `113` | **`0.0531`** | `0.0708` | — |
| **Goal Count** | `1` | `56` | `0.1607` | `0.3214` | `0.0000` |
| | `2` | `159` | `0.1006` | `0.0252` | `0.3208` |
| | `3` | `69` | **`0.0290`** | **`0.0000`** | **`0.7971`** |
| | `4–8` | `43` | `0.1628` | `0.0698` | **`0.7907`** |
| | `overflow` | `3` | `0.0000` | `0.0000` | `—` |

- `A0` drops from `32.14%` on 1-goal items to `2.52%` on 2-goal items and `0.00%` on 3-goal items (`missing_goal` accounts for `47.2%` of all `A0` errors).
- `M15_5` omits at least one goal on **`79.7%`** of 3-goal items and **`79.1%`** of 4–8-goal items, while Chinese accuracy (`5.31%`) lags English (`15.52%`) by `3x` due to unmodeled Chinese clause delimiters (`；`, `，`, `先…再…`) and implicit relational phrases.
