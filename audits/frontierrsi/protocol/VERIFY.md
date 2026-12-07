# FrontierRSI second pass: verifier brief

A first reviewer judged each task below under `REVIEW_PROTOCOL.md` (same folder) and marked the Epoch scoring item
`fail` or `unclear`. The verdict rests on these calls: 3 fail + 11 unclear = 14 of 27 tasks; the Flawed threshold
is 20% (6 tasks). Your job is the second pass. **Try to refute each claim.** Do not assume the first reviewer is
right. If a claim survives a serious attempt to refute it, confirm it.

Paths: `FRSI=<FRSI>`. Read
`$FRSI/review/REVIEW_PROTOCOL.md` for inputs and helpers, and `$FRSI/review/leaderboard.txt` (leaderboard analysis:
the published scores reproduce exactly; 309 of 486 valid agent trials score 0 for being more than 10% from the best).

## Inputs (read-only)
- First review: `$FRSI/review/data/task_reviews/<task>.json`, `$FRSI/review/tasks/<task>.md`, and the first
  reviewer's scripts in `$FRSI/review/scratch/<batch>/` (A: kernels/bulk/separated; B1: pre-training; B2:
  post-training; C: harness/inference; D: other kernels).
- Site data `$FRSI/site/data.js`, run lists `$FRSI/data/tasks/`, trajectories `$FRSI/data/traj/`, public task code
  `$FRSI/repo/tasks/` (commits f732544 and 99b9ffc). Helper: `python3 -I $FRSI/scripts/atif.py <trial json> [n|grep re]`.

## The counting rule (same as our earlier reviews)
A task counts toward the Flawed threshold only if a **confirmed scoring defect materially affects its scores**:
- a false positive or false negative (legitimate work zeroed or marked down by a grader bug, knife edge,
  infrastructure, or a rule the agent was never given) **and** it changes which model wins the task or moves a
  top-half model's task score by more than about 0.05, or zeroes legitimate work; or
- a grader/instruction mismatch, an unreachable or saturated reward, or a split that makes the task unable to rank
  models on the stated capability, with evidence that it does so here.

**Noise and the 90%-of-best rule (apply consistently):**
- The 90%-of-best rule by itself is a documented (README, site), monotone transform of each task's raw metric. Alone it
  is not a counted defect. Agents were not told about it, but the instructions set no target ("as fast as possible",
  "maximize solved"), so it did not change what they should optimize. Report it; do not count it on its own.
- **Noise counts as a KNIFE_EDGE/NOISE defect only when confirmed by direct evidence in this benchmark's own data**
  that the same or an equivalent submission produces results spanning the reward window: e.g. an agent re-running the
  identical file or config and getting results on both sides; the identical baseline probe timing differently across
  trial containers by more than the window; the anchor trial's own repeated measurements disagreeing with its graded
  value by enough to move rewards. It must then change the task winner, or move a top-half model's task score by more
  than about 0.05, or zero legitimate work. This matches our FrontierCS 2 review, where the authors' reference
  solution failed its own bar on repeat runs.
- A simulated or statistical estimate alone (e.g. binomial resampling at the observed rate) is **UNCLEAR**, not
  confirmed: it is an upper bound.
- A trial marked failed/invalid whose cause is not public is a false negative only with evidence that the submitted
  work meets the stated requirements on the graded inputs (or that the grader or infra failed); rejected with evidence
  of a genuine failure; otherwise UNCLEAR.
- Winner changes between the task's own grader score and the 90%-of-best reward count only if agents demonstrably
  acted on an instructed target that the leaderboard then contradicts (as in our OpenWorldEngineer review).

## Per task
1. Restate each claimed defect in one line. Re-derive the key evidence yourself: read the cited code and trace steps,
   recompute numbers (rewards from raw, winners under each scenario) with your own `python3 -I` script under
   `$FRSI/review/scratch/verify/`.
2. Look for refutations: misread code or trace? a stated rule that permits or forbids it? is the "same submission"
   really the same (same file, same config)? is the effect within the window? would a reasonable reviewer disagree?
3. Decide each defect `CONFIRMED` / `REJECTED` / `UNCLEAR`, and the task `counts` / `does_not_count` / `unclear`.

## Output
Write `$FRSI/review/data/verify/<task>.json`:
```json
{"task": "...", "first_pass": "fail|unclear",
 "defects": [{"type": "...", "result": "CONFIRMED|REJECTED|UNCLEAR", "evidence": "short", "recomputed": "numbers"}],
 "outcome": "counts|does_not_count|unclear", "note": "one or two sentences"}
```
Never execute benchmark or trace code. Write only under `$FRSI/review/data/verify/` and `$FRSI/review/scratch/verify/`.
Reply with a table: task | first pass | your outcome | why (one line).
