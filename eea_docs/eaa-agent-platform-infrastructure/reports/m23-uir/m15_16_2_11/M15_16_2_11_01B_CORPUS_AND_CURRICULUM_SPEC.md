# NLA M15.16.2.11 — 0.1B Foundation Corpus & Curriculum Specification

## 1. Empirical Findings Driving Corpus Design
- **Phase 3 (`MathGen620`)**: Explicit composition-signature deduplication (`compute_composition_signature`) prevents template leakage while guaranteeing 12/12 numeric-type coverage (`QUANTITY, TIME, DATE, PERCENTAGE, FRACTION, RATIO, RATE, UNIT_VALUE, IDENTIFIER, ORDER_INDEX, IRRELEVANT_NUMBER, UNKNOWN_NUMERIC_TYPE`).
- **Phase 5 (`Depth<=3` vs `Depth-4` Curriculum Bridge)**: Models trained strictly on `Depth <= 3` score **`0.0000` on Depth `4–6`** across all 3 seeds (`CandB..CandF`). Adding just `36` Depth-4 bridge examples (`Obj_F`) pushes `CandF_RecurrentAWM` to `G_Difficulty_4Step = 0.3333`, `Sealed d=4 = 0.4000`, and zero-shot `d=5 = 0.1667`.
- **Phase 6 (`Cross-Domain Transfer`, `n=63`, 7 Categories)**: Math-only models transfer poorly zero-shot (`CandE = 0.0317`, `CandF = 0.0794`). Adding `28` disjoint non-math calibration items lifts `CandF` to **`0.4921` Neural / `0.5079` Hybrid** (`inventory = 1.0000`, `rules = 0.7778`, `resource_capacity = 0.5556`, `scheduling = 0.5556`), while `causal_threshold` (`0.1111`) and `budget_and_allocation` (`0.1111`) require broader pretraining coverage.

## 2. Recommended `0.1B` Corpus Mix (`2.5B` Tokens Pretraining + `450K` Verified IR Pairs SFT)
| Corpus Pillar | Pretraining Share | SFT Share | Required Properties |
| --- | ---: | ---: | --- |
| Bilingual EN/ZH + Code-Switched Technical Prose | `45%` | `10%` | Balanced EN/ZH/Mixed registers (`4K–8K` long-context logs + noisy headers) |
| Symbolic Algebra, Code & Formal Proofs | `25%` | `15%` | SymPy-verified intermediate derivations, exact `Fraction` rational chains |
| Multi-Step Compositional Math IR (`PredMathIR v4`) | `20%` | `50%` | Curriculum Depths `1–2 (30%) -> 3–4 (45%) -> 5–8 (25%)`; unseen operator permutations (`signature`-balanced) |
| Cross-Domain Non-Math Reasoning (`7` Categories) | `10%` | `25%` | `state_conservation`, `resource_capacity`, `causal_threshold`, `scheduling`, `inventory`, `budget`, `rule_eval` + `CONTRADICTION` / `UNDERDETERMINED` clarification |

## 3. Hard Anti-Shortcut & Counterfactual Hygiene
- Every multi-entity transfer/allocation template MUST include **paired counterfactuals (`former` vs `latter`, `ADD` vs `SUB`, `before` vs `after`)** so operator heads cannot collapse onto surface priors.
- Every `Depth >= 3` family MUST include **distractor timestamps (`HH:MM`), dates (`YYYY-MM-DD`), ticket IDs (`#402`), and irrelevant counts** (`12/12 NUMERIC_TYPES`) to enforce role/type separation.
