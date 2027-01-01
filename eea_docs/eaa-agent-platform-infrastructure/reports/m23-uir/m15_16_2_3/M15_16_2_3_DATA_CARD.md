# NLA M15.16.2.3 Role-Centered Semantic Grounding Data Card

## 1. Benchmark Scope & Zero-Leakage Splits

Built from scratch in `eaa-agent-platform-infrastructure/training/nla/m23-uir/m15_16_2_3/m15_16_2_3_build_dataset.py` (`960` total examples) with **strictly disjoint domains, entity pools, and canonical semantic frames** across all four splits (`m15_16_2_3_leakage_audit.json`):

| Split | Count | EN | ZH | Mixed | `COMPLETE` | Non-`COMPLETE` (Missing/Ambig/Coref) | Label Storage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Train` (`role_grounding_train_480.jsonl`) | `480` | `319` | `110` | `51` | `432` | `48` (`15 MS, 16 MD, 9 AMB, 8 URC`) | Public workspace / Release |
| `Dev` (`role_grounding_dev_120.jsonl`) | `120` | `82` | `26` | `12` | `108` | `12` (`4 MS, 4 MD, 2 AMB, 2 URC`) | Public workspace / Release |
| `Sealed Held-out` (`sealed_heldout_200_inputs.jsonl`) | `200` | `134` | `45` | `21` | `180` | `20` (`6 MS, 7 MD, 4 AMB, 3 URC`) | Inputs public; labels private local only |
| `Blind OOD` (`blind_ood_160_inputs.jsonl`) | `160` | `107` | `36` | `17` | `144` | `16` (`4 MS, 6 MD, 3 AMB, 3 URC`) | Inputs public; labels private local only |

*Key: `MS = MISSING_SOURCE`, `MD = MISSING_DESTINATION`, `AMB = AMBIGUOUS`, `URC = UNRESOLVED_COREF`.*

### Disjoint Domain & Verb Isolation
- **Train domains (10 EN / 5 ZH)**: `atelier, station, bakery, foundry, harbor, academy, clinic, studio, quarry, nursery` (`北画室/南画室`, etc.).
- **Dev domains (6 EN / 3 ZH)**: `observatory, library, greenhouse, lighthouse, museum, pharmacy` (`猎户座穹顶/织女星穹顶`, etc.).
- **Sealed Held-out domains (8 EN / 4 ZH)**: `orbital_pod, hydro_plant, biotech_suite, freight_yard, wind_station, aquarium, vineyard, archive`.
- **Blind OOD domains (8 EN / 4 ZH)**: `glacier_camp, cobalt_mine, solar_barge, ceramic_kiln, alpine_lodge, radar_outpost, coral_reef, timber_mill`.
- **Blind OOD Strictly Unseen Verb Lemmas** (`0` appearances in Train or Dev):
  - EN transfer/passive: `dispatches/dispatched, conveys/conveyed, remits/remitted, transmits/transmitted, forwards/forwarded`
  - EN recipient: `retrieves, procures, accepts, inherits`
  - EN communication: `relays/relayed, briefs/briefed`
  - ZH transfer/recipient/comm: `划转, 输送, 派发, 转运, 获取, 签收, 接手, 传达`
  - Unseen construction combination in Blind OOD: `Provided seals hold, <theme> is <unseen_passive> to <dst> by <src>.` (conditional + passive + unseen verb).

---

## 2. Construction Coverage (All 14 Required Categories)

1. `en_active_svo` — canonical SVO transfer (`A sends X to B.`)
2. `en_passive_by` — passive with `by`-agent & fronted-`by` + agentless `MISSING_SOURCE` (`X was sent to B by A.` / `X was delivered to B without a sender manifest.`)
3. `en_prep_dative` — fronted prepositional frames (`To B, A transferred X.`, `From A, X was shipped directly to B.`)
4. `en_recipient_verb` — recipient-as-subject (`B receives X from A.`, `From A, B obtains X.`)
5. `comm_transfer` — `COMMUNICATION_TRANSFER` active & passive (`A reports audit to B.`, `B was notified about audit by A.`)
6. `relative_multi_clause` — embedded relative clauses (`X, which arrived early, was shipped to B by A.`)
7. `coreference_pronoun` — pronoun (`it`) and anaphora (`the former` / `the latter`)
8. `negation_condition_temp` — `NEGATED` (`did not send ... during lockdown`) & `CONDITIONAL` (`If inspection clears, ...`)
9. `zh_svo` — Chinese `向` / `从...收到` (`猎户座穹顶向织女星穹顶发送了12枚镜片。`, `猎户座穹顶从织女星穹顶收到了12枚镜片。`)
10. `zh_ba_bei` — Chinese `把` & `被` + omitted-destination (`X被A发送往B。`, `A把X转交出库，去向待定。`)
11. `zh_prep_cong_xiang_you` — Chinese `由...向...` & `收到来自...`
12. `underspecified_missing_ambig` — `MISSING_SOURCE`, `MISSING_DESTINATION`, `AMBIGUOUS`, `UNRESOLVED_COREF`
13. `mixed_zh_en` — code-switched EN entities + ZH prepositions/verbs & vice-versa
14. `cross_sentence` — two-sentence discourse & cross-lingual continuation

Every `COMPLETE` slot generates matched paraphrase groups (`group_id`) across constructions and reversed-direction counterexamples (`base_pair_id`, `is_reversed_in_group`).

---

## 3. Leakage Audit & 25% Independent Validation Pass

- **Cross-split overlaps (`m15_16_2_3_leakage_audit.json`)**: `0` text overlaps, `0` domain overlaps, `0` frame-signature overlaps, `0` blind verb lemmas in Train/Dev (`all_zero_leakage: true`).
- **25% Independent Annotation Consistency Pass**: `240 / 240` (`100.0%`) sampled examples verified exact substring equality `text[char_start:char_end] == span_text`, non-empty `Stage2BilingualTokenizer` token alignment, and status/role consistency (`COMPLETE` -> all 3 distinct roles present; `MISSING_SOURCE` -> `source is None`, etc.).
- **Artifact SHA-256 Pins**:
  - `role_grounding_train_480.jsonl`: `aabe6c832179f808eb1af4ecbdd901e59fdb9baf61f165443bdb245a902ee0f0`
  - `role_grounding_dev_120.jsonl`: `a0f5dfe78eb576e3668af8f98edbf11b230cc0c39903a5c52beae1e8909eec63`
  - `sealed_heldout_200_inputs.jsonl`: `5df4ae5bcf364f0aa4a41679a6e0d54f0bab52e378c7b9007251de9bf65d0fc6`
  - `sealed_heldout_200_labels.jsonl` (private local only): `a39b72a588c82f9af9b90f9f6dc564a7bda8ee34242bc8ab0fe4f935bd3120cd`
  - `blind_ood_160_inputs.jsonl`: `f7a068d123df5a67ba837fc7aaaf7180590f68f6ab12950f8f5587a92a4ec234`
  - `blind_ood_160_labels.jsonl` (private local only): `cc657005420003a88aae4d0cf56c7e3055668d1814ed8c9a8eb1cea16894fc46`
- **Exposed Historical M15.16.2.2 Sets**: `foundation_direction_heldout_160pairs.jsonl` and `foundation_direction_blind_160pairs_v2.jsonl` were treated strictly as exposed diagnostic data only. `M15.16.2 Held-out140` was never accessed.
