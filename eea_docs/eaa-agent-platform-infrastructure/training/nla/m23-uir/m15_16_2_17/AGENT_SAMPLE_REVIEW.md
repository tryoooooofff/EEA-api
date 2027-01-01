# Agent spot review, not independent human review

Inspected 20 deterministic, evenly spaced queue examples (10 DRCD Chinese, 10 SQuAD English). Examples show why offset checks are insufficient:
- `v17q-00a2831bcd6cb4e57ca9`: question asks when the next series **started**, but supporting sentence states when it was **confirmed**; answer is not established as the start interval.
- `v17q-034d67086fe51e5eb19d`: source context calls an historical emperor current; the relationship answer may be supported but the passage contains a stale statement.
- `v17q-0510b2bee4b708f6a566`: the answer span is an entire parenthetical clause rather than the requested amount; a concise repair would need explicit review.
- `v17q-068e11eecfd23f722286`: passage includes sensitive descriptions involving minors and should not be promoted without appropriate safety review.

These are observed examples, not a representative prevalence estimate. No record was repaired or promoted as a consequence. All 4,400 remain quarantined. The same automated agent conducted this review; zero independent human reviewers participated.
