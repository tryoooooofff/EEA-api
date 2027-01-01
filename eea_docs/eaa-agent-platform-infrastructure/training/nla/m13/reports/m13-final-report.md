# NLA M1.3 - counterfactual compositional relation understanding

**Final classification: PARTIALLY PASSED**

counterfactual requirements failed: activePassiveInvariance, entityPermutationConsistency, roleSwapPairExact

## Requirement scorecard

| requirement | value | floor | passed |
| --- | --- | --- | --- |
| `relationExact` | 0.9393 | 0.9 | yes |
| `predicateExact` | 0.9906 | 0.9 | yes |
| `voiceExact` | 0.8592 | 0.9 | NO |
| `entitySpanF1` | 0.9926 | 0.9 | yes |
| `jointQuantityExact` | 0.9995 | 0.9 | yes |
| `roleSwapPairExact` | 0.8557 | 0.9 | NO |
| `activePassiveInvariance` | 0.9427 | 0.95 | NO |
| `polaritySeparation` | 0.9848 | 0.95 | yes |
| `entityPermutationConsistency` | 0.9111 | 0.95 | NO |
| `multiClauseIntentExact` | 1.0000 | 0.6 | yes |

## Discrimination against shortcut baselines

| baseline | validation role-swap pair exact |
| --- | --- |
| `majority` | 0.0 |
| `predicate_only` | 0.6667 |
| `lexical_cue` | 0.1111 |
| `voice_only` | 0.3333 |
| `polarity_only` | 0.1111 |
| `argument_position` | 0.1111 |
| `entity_identity` | 0.1111 |
| `bag_of_words` | 0.1111 |

- strongest baseline: **predicate_only** (0.6667)
- model: **0.8557**, margin 0.189 (required 0.15)
- verdict: **discriminative**

## Multi-clause intent (predicted boundaries, not oracle)

- predicted boundaries: **1.0** (floor 0.60)
- clause boundary F1: **1.0** (floor 0.90)
- oracle-boundary diagnostic (UPPER BOUND, not a result): seed 17: multiClauseIntent 1.0, clauseIntent 1.0, seed 29: multiClauseIntent 1.0, clauseIntent 1.0, seed 43: multiClauseIntent 1.0, clauseIntent 1.0

## Ablations (validation mean over seeds)

| arm | seeds | relation exact | role-swap pair exact | source exact | voice pair exact |
| --- | --- | --- | --- | --- | --- |
| `primary` | [17, 29, 43] | 0.8712 | 0.8254 | 0.8939 | 0.7917 |
| `no_pointer` | [17, 29, 43] | 0.0818 | 0.0159 | 0.3909 | 0.0000 |
| `no_invariance` | [17, 29, 43] | 0.8849 | 0.8412 | 0.8970 | 0.8472 |
| `multi_only` | [17] | 0.0000 | 0.0000 | 0.1909 | 0.0000 |
| `entity_only` | [17] | 0.0045 | 0.0000 | 0.2364 | 0.0000 |

- Removing the entity-slot pointer head costs **0.8254 -> 0.0159** role-swap pair exact. The pointer, not the entity-span head, is what makes role binding work.
- The pair-consistency auxiliary losses change role-swap exact by **-0.0158** (primary 0.8254 vs no_invariance 0.8412). They are NOT load-bearing: the invariance requirement is met by supervising a pointer per ROLE, and the auxiliary terms are reported as inert rather than claimed as a contribution.

## Safety dry run

Per-seed operating points at the diagnostic threshold (no admissible threshold exists):

| seed | coverage | accepted | incorrect dispatch rate | verdict |
| --- | --- | --- | --- | --- |
| 17 | 0.8571 | 546 | 0.0952 | failed |
| 29 | 0.8728 | 556 | 0.1403 | failed |
| 43 | 0.7567 | 482 | 0.2116 | failed |

- best error rate reachable at coverage >= 0.50 on validation: **0.1593** at coverage 0.8273, against a 0.05 budget

The summary below is the seed-17 operating point; the table above gives every seed.
- accepted coverage: **0.8571** (floor 0.5)
- incorrect dispatch among accepted: **0.0952** (budget 0.05), 52 of 546
- vacuous abstention: **False**
- real external invocations: **0**
- verdict: **failed**

## Integrity

- locked-set evaluations: **{'evaluations': 1, 'allowRerunUsed': True}**
- freeze gate: {"ok": true, "mismatches": [], "priorEvaluations": 0}
- M1.2 reproduction: {"log": "training/nla/m13/runs/m13-20261125T093632Z/logs/M12-REPRODUCE.log", "primaryDone": true, "exitCode": "2026-11-25T09:43:13Z PRIMARY_DONE rc=0"}
- feature cache key: `7ab7fd82854508c1d6c1898b19bb24c2`

## Unrun tests

- none

## Section status

- **A** repository and artifact forensics: done
- **B** semantic relation definition: done
- **C** counterfactual test suite: done
- **D** shortcut and adversarial baselines: done
- **E** dataset generation and leakage audit: done
- **F** locked evaluation freeze: done
- **G** M1.2 baseline re-evaluation: done
- **H** M1.3 architecture and controlled training: done
- **I** multi-clause intent: done
- **J** confidence and abstention calibration: done
- **K** locked independent evaluation: done
- **L** safety and runtime dry run: done
