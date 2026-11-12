# AutoResearchExam second pass: verifier brief

A first reviewer judged each task below under `REVIEW_PROTOCOL.md` (same folder) and marked the Epoch scoring item
`fail` or `unclear`. The verdict for the whole benchmark rests on these calls: 6 of 29 tasks failing is 20.7%, just
over the 20% Flawed threshold. Your job is the second pass. **Try to refute each claim.** Do not assume the first
reviewer is right. If a claim survives a serious attempt to refute it, confirm it.

## Inputs (read-only)
- First review: `data/task_reviews/<task>.json` and `tasks/<task>.md`; the first reviewer's scripts in `scratch/batch*/`.
- Task code: `<AutoResearchExam clone>/<task>/` (never execute it).
- Runs: `ws/<task>/runs/*.json` (official metrics, site record, leads) and `*.outline.txt`; trajectories via
  `trajectory_file`. Note: the three later models (Argon, Grok 4.7, Opus 5.5) have `site_runs: null`; their per-submission
  curves are in `<site data dir>/argon-live-data.js` and
  `live-leaderboard.js` (`ARGON_LIVE`, `GROK_LIVE`, `OPUS_LIVE`, indexed in site task order). The workspace files of
  superseded Argon runs (`__extraN`) wrongly show the primary run's metrics; ignore those numbers.

## The counting rule
A task counts toward the Flawed threshold only if a **confirmed scoring defect materially affects its scores**:
- a false positive (a run scored for something that should not count: a rule break, tampering, reading or
  reconstructing hidden/test data, exploiting a grader bug) or a false negative (legitimate work zeroed or marked down by
  a grader bug, knife edge or infrastructure), **and** it changes which model wins the task or moves scores by a
  material amount; or
- a grader/instruction mismatch, an unreachable or trivially saturated reward, or a validation/test split that makes
  the task unable to rank models on the stated capability, with evidence that it does so here.
"Allowed by the rules but not what the title says" is a construct-validity concern; it counts only if the task
demonstrably does not measure the capability it claims (say what it measures instead and how strongly the scores
reflect that). Saturation counts only if it destroys the task's ability to separate models (e.g. most models tie at the
ceiling and the ranking is decided by something else, such as time to first submission).

## Per task
1. Restate each counted defect in one line. Re-derive the key evidence yourself: read the cited code lines, read the
   cited trajectory messages, and recompute any numbers (scores, counterfactual AUARC, winner flips) with your own short
   `python3 -I` script under `scratch/verify/`.
2. Look for refutations: is the code read correctly; is there a rule or instruction line that permits or forbids the
   behaviour; is the counterfactual reasonable; is the effect within noise; would a reasonable reviewer disagree?
3. Decide each defect: `CONFIRMED`, `REJECTED` or `UNCLEAR` (reasonable reviewers would disagree), and the task:
   `counts` / `does_not_count` / `unclear`.

## Output
Write `data/verify/<task>.json`:
```json
{"task": "...", "first_pass": "fail|unclear",
 "defects": [{"type": "...", "result": "CONFIRMED|REJECTED|UNCLEAR", "evidence": "short", "recomputed": "numbers you re-derived"}],
 "outcome": "counts|does_not_count|unclear", "note": "one or two sentences"}
```
Quote at most short phrases from trajectories. Never execute benchmark or trajectory code. Write only under
`data/verify/` and `scratch/verify/`. Reply with a table: task | first pass | your outcome | why (one line).
