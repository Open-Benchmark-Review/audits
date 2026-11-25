# OpenWorldEngineer second pass: verifier brief

A first reviewer judged each task below under `REVIEW_PROTOCOL.md` (same folder) and marked the Epoch scoring item
`fail` or `unclear`. The verdict for the whole benchmark rests on these calls: 1 fail + 5 unclear = 6 of 26 tasks
(23%), against a Flawed threshold of 20% (6 tasks). Your job is the second pass. **Try to refute each claim.** Do not
assume the first reviewer is right. If a claim survives a serious attempt to refute it, confirm it.

Paths: `OWE=<OWE>`. Read `$OWE/review/REVIEW_PROTOCOL.md`
for inputs and helper scripts, and `$OWE/review/EARLY_FINDINGS.md` (items 1-10) for what is already established.
Use `$OWE/review/scratch/A/ol.py` (a tolerant copy of the outline helper; `scripts/outline.py` is also fixed now).

## Inputs (read-only)
- First review: `$OWE/review/data/task_reviews/<task>.json` and `$OWE/review/tasks/<task>.md`; the first reviewer's
  scripts in `$OWE/review/scratch/<batch>/` (A: b300, gpu4pyscf; B: smollm2; C: oxilite; D: stateful-parquet,
  streaming-etl). Batch A's per-attempt reward vs task_reward: `$OWE/review/scratch/A/metrics_with_task_reward.json`.
- Task code: `$OWE/repo/tasks/<task>/` (never execute it). Traces: `$OWE/traj/<task>/`. Index: `$OWE/site/index.json`
  (note the `zeroed` field on 9 trials). Site data: `$OWE/site/data.js`. Harness docs: `$OWE/harness/docs/`.

## The counting rule (same as our earlier reviews)
A task counts toward the Flawed threshold only if a **confirmed scoring defect materially affects its scores**:
- a false positive (an attempt scored for something that should not count) or a false negative (legitimate work
  zeroed or marked down by a grader bug, knife edge, infrastructure, or a rule the agent was never given), **and** it
  changes which model wins the task or moves a model's task score by a material amount (as a guide, more than about
  0.05 on the 0-1 task scale for a model in the top half, or a rank change beyond near-ties); or
- a grader/instruction mismatch, an unreachable or trivially saturated reward, or a validation/test split that makes
  the task unable to rank models on the stated capability, with evidence that it does so here.

**Two-reward tasks (b300, gpu4pyscf, int4, seismic, streaming-etl).** The leaderboard `reward` is a monotone curve
over the same measurement as the instructed `task_reward`. Rule for consistency: the untold curve alone is NOT a
counted defect when it only rescales (order of attempts preserved, winner and non-tied ranks unchanged). It counts
when agents demonstrably acted on the instructed target (e.g. stopped at the stated full-credit point) **and** the
curve then changes the task winner or materially reorders models. Apply this rule; if you think it is wrong, say so
separately.

"Unexplained zero" is not a confirmed false negative: confirm one only with evidence that the submitted work meets
the verifier's stated requirements on held-out inputs (or that the grader/infra failed), or reject it with evidence
of a genuine failure (e.g. a held-out property the code mishandles). If neither can be shown, the defect is UNCLEAR.

## Per task
1. Restate each claimed defect in one line. Re-derive the key evidence yourself: read the cited code lines and trace
   steps, and recompute numbers (task scores, winner under each scenario, bootstrap) with your own short
   `python3 -I` script under `$OWE/review/scratch/verify/`.
2. Look for refutations: misread code? a rule or instruction line that permits or forbids it? a reasonable
   counterfactual? within noise? would a reasonable reviewer disagree?
3. Decide each defect `CONFIRMED` / `REJECTED` / `UNCLEAR`, and the task `counts` / `does_not_count` / `unclear`.

## Output
Write `$OWE/review/data/verify/<task>.json`:
```json
{"task": "...", "first_pass": "fail|unclear",
 "defects": [{"type": "...", "result": "CONFIRMED|REJECTED|UNCLEAR", "evidence": "short", "recomputed": "numbers"}],
 "outcome": "counts|does_not_count|unclear", "note": "one or two sentences"}
```
Never execute benchmark or trace code. Write only under `$OWE/review/data/verify/` and `$OWE/review/scratch/verify/`.
Reply with a table: task | first pass | your outcome | why (one line).
