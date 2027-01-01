# M2.1 Bounded Replanner — semantic-preservation audit

Date: this session, prior to Neural Planner integration. Scope: every repair strategy that existed
in `src/lib/nla/m21/replanner.ts` as of commit `a12c7f6`, audited against the standing rule: **a
repair may only be applied when it is uniquely determined, grounded in the original request, and
independently verifiable — otherwise the Replanner must reject or request clarification.** No
strategy may silently reinterpret the user's intended mathematical operation.

## Strategy-by-strategy verdict

### 1. `redirect_distractor_slot` (fired on `slot_out_of_range` / `unbound_operand` / `distractor_slot_used`)

**Before:** picked the *nearest* unused `NUM` slot by `|slot - near|` distance, with no check that it
was the *only* plausible candidate. On a three-step chain with two spare `NUM` spans this would
silently guess one of them.

**Verdict: NOT SAFE AS WRITTEN. Narrowed, kept.** A plan reference to an invalid/distractor slot *is*
a well-defined defect (the Planner pointed somewhere that cannot be the operand), but picking its
replacement is only uniquely determined when **exactly one** valid `NUM` slot remains unclaimed by
the rest of the plan. Rewritten as `redirect_to_unique_alternative_slot`:
- Collects every invalid reference in the plan (initial slot and/or any step's operand slot).
- If there is **more than one** invalid reference at once, the joint reassignment is not uniquely
  determined (which invalid reference maps to which spare slot is itself a guess) → **rejected**,
  not repaired.
- If there is exactly one invalid reference, computes the set of `NUM` slots not already claimed by
  the plan's *valid* references. Zero candidates → **unrepairable**. More than one candidate →
  **ambiguous**, routed to clarification, never guessed. Exactly one candidate → the only coherent
  reading of the sentence, applied and then re-verified from scratch (never trusted blindly).

### 2. `deduplicate_slot_usage` (fired on `duplicate_slot_usage`)

**Before:** when the same slot was referenced twice, redirected the *second* occurrence found to the
nearest unused slot — an arbitrary choice between "the first mention was wrong" and "the second
mention was wrong," with no way to tell which, and no uniqueness check on the replacement either.

**Verdict: REMOVED.** Which occurrence of a duplicated slot is the mistake is not recoverable from
the plan alone — reusing the same literal twice is not inherently wrong (e.g. "double it, then add
the original back" legitimately reuses one number), so silently moving one occurrence elsewhere can
change the answer to a *different, unintended* calculation. This is now always treated as
**unrepairable**: the Replanner never resolves it, and the pipeline reports `unresolved`/clarification
rather than fabricate a fix.

### 3. `divide_by_zero_fallback_to_multiply` (fired on `division_by_zero`)

**Before:** silently replaced the `divide` operation with `multiply` whenever the divisor ground to
zero.

**Verdict: REMOVED, per explicit instruction.** This is exactly the failure mode the standing rule
forbids: it changes the user's requested operation (division) to a different operation
(multiplication) without any grounding in the text — "the division happened to fail" is not evidence
that multiplication was intended. A zero divisor means either (a) the source problem is genuinely
contradictory/impossible, or (b) the Planner's argument extraction pointed at the wrong slot — case
(b) is already covered by strategy 1 above if a unique alternative, non-zero `NUM` slot exists.
There is no case in which silently swapping the operation is the uniquely-determined, independently
verifiable fix. `division_by_zero` is now always **unrepairable** by this module.

### 4. `truncate_to_max_steps` (fired on `step_count_out_of_bounds`)

**Before:** silently dropped every step past the third, keeping the first three.

**Verdict: REMOVED.** Dropping steps changes the actual computed answer — the truncated plan computes
a materially different number than the one the (too-long) candidate implied. There is no principled
reason the *first* three steps, rather than any other three, are the ones that preserve intent.
`step_count_out_of_bounds` is now always **unrepairable**.

### 5. `relax_declared_output_type` (fired on `declared_output_type_mismatch`)

**Before:** blindly set `expectedOutputType` to `"float"` without recomputing what the type actually
is.

**Verdict: SAFE, KEPT, TIGHTENED.** This repair never touches which numbers or operations are used —
it only corrects a metadata label (the Planner's own declared output type) to match what the
*already-grounded, unchanged* arithmetic chain actually produces. The real type is a deterministic
fact about numbers already fixed by the rest of the plan, so it is uniquely determined; it is
grounded in the original request because the operations/operands are untouched; and it is
independently verifiable because the Critic/Verifier recompute the chain from scratch regardless.
Tightened in two ways: (1) it only fires when `declared_output_type_mismatch` is the **sole** failure
reason — never alongside a slot/operand defect, so it can never paper over a different, unresolved
problem; (2) it now replays the grounded chain itself to compute the *actual* resulting type, rather
than hardcoding `"float"` (today's Verifier only ever flags this case in the integer→non-integer
direction, but hardcoding the replacement was still the wrong discipline to leave in the code).

## Net effect

Of five original strategies, **two remain** (`redirect_to_unique_alternative_slot`,
`relax_declared_output_type`), both re-gated to fire only when the fix is the single possible
grounded reading. The other three are deleted outright rather than disabled-by-flag, so there is no
dead code path that could be silently re-enabled. `attemptRepair` now returns a three-way result
(`repaired` / `ambiguous` / `unrepairable`) instead of a nullable outcome, so `bridge.ts` can route a
genuinely ambiguous case to **clarification** instead of conflating it with "no fix exists."
