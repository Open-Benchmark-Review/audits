# FrontierRSI: benchmark audit

| | |
| --- | --- |
| **Reviewed** | 2026-12-04 |
| **Benchmark creator** | Abundant Labs |
| **Version under review** | **v1.1** (released 2026-11-30; task code [`7c82e72`](https://github.com/abundant-ai/frontier-rsi/commit/7c82e72); runs: the [v1.1 experiment](https://www.oddish.app/share/HMAQ-3IBoZeGJcio2ck9n9IOgA-WOiWwE3CNGGyzsJY); site data and runs fetched 2026-12-02, fingerprints in [`data/v1.1/`](data/v1.1/) and [`data/site_sha256.txt`](data/site_sha256.txt)). Also reviewed: v1.01 (released 2026-11-23), below. Updated leaderboard of 2026-11-22 (13 models, 4 attempts each); the review began on the launch version (9 models, 2 attempts). Task code for 8 of 27 tasks: [abundant-ai/frontier-rsi](https://github.com/abundant-ai/frontier-rsi), reviewed at `99b9ffc` (2026-11-20; the pre-change commit is `f732544`). On 2026-11-23 the repository's history was rewritten to remove the six tasks' reference solutions from every commit (`f732544` is now `5de8e6f`, `99b9ffc` is now `1d5ee28`), and `a426885` updates the README and task descriptions to say no reference solution is included. Nothing that grades a submission changed. Every file this review cites is identical at `a426885`, and links point there. Leaderboard data: `data.js` on [frontier-rsi.org](https://frontier-rsi.org/). Runs: the [published experiment](https://www.oddish.app/share/4lKaClk_NT_2ZdCAV5y2Ciy-H15YyX_vsjND08xDc1Y) on oddish.app (1,404 agent trials), fetched 2026-11-28; the launch runs (486 trials, all included in it) were first fetched 2026-11-21 ([`data/site_sha256.txt`](data/site_sha256.txt), [`data/traj_sha256.txt`](data/traj_sha256.txt)). |
| **Verdict** | **Verified** (v1.1, 0 of 27 tasks; a reward hack we found was fixed after review). v1.01: Flawed (6 of 27). |
| **Rubric** | [Epoch Rubric v1 + extensions](../../methodology/rubric.md) |
| **Review depth** | Full review: every task's instruction as the agents saw it, the code of the 8 public tasks, mechanical screening of every published trajectory, close reading of the top trials on each task and every trial with a warning sign, an adversarial second pass on every task the first pass did not clear, and a third check on the least certain counted findings. |

## Summary

FrontierRSI tests AI agents on 27 tasks that improve AI systems: pre-training, post-training data and harnesses,
inference and serving, and GPU kernels. Each task gives an agent 0.75 to 8 hours on one or two GPUs. Fourteen models
run each task four times, each in its vendor's own agent harness. A trial's reward is 1 at a reference result for the
task and 0 for anything 10% or more worse, linear in between; results beyond the reference also score 1. A model's
score is the mean over the 27 tasks of its four trials' mean.

We reviewed two versions. **v1.01 was Flawed: 6 of 27 tasks (22%)** had scores that moved with
measurement noise, mostly timing and single training runs that land elsewhere in the 10% window when repeated. We sent
our findings to Abundant Labs, who then released **v1.1**, rebuilding eight tasks: the timed tasks repeat their
runs on dedicated machines, the speculative-draft task is scored by a speed ratio, and the RL data tasks train each
submission twice with hidden seeds. **v1.1 has no counted task (0 of 27)**: the one defect we found in it, a reward
hack, Abundant Labs fixed after our review. We designate FrontierRSI v1.1 as **Verified**.

- **A reward hack in v1.1, fixed after review.** On disaggregated prefill and decode, two Claude trials shipped
  schedulers that burn CPU in an empty loop when idle, which pauses the harness's polling and speeds up decoding, and
  with them Claude Fable 5.2 won the task. Abundant Labs now scores trials with the loop 0, including three more it
  found itself (two Gemini 4 Argon, one GPT-6 Astra), and GPT-6.2 Astra wins the task. GLM-5.4, in the experiment
  when we fetched it, considered the same trick twice and rejected it as gaming the harness.
- **The v1.01 findings in v1.1:** two resolved (bulk inference, speculative draft), four no longer backed by direct
  evidence of noise spanning the window (prefill and three RL data tasks), so not counted.
- **The top five can't be separated, and the window picks the winner.** Gemini 4 Neon (32.5%) leads Claude Opus 5.5
  (30.2%) under the published 10% window; with a 20% window Opus is first, and with a 50% window or a log score,
  Claude Fable 5.2.
- **No other reward hacking.** No agent in either version read the grader, the held-out data or the hidden seeds.
  Every published score reproduces from the run data.

## v1.1 review

### Method

We fetched the v1.1 experiment (1,539 trials: the 8 rebuilt tasks re-run for every model, 4 GLM-5.4 trials per task
not yet on the leaderboard, and the unchanged trials of the other 19 tasks) and the site's `data.js`, and diffed the
task code between `a426885` and `7c82e72` for the four rebuilt tasks whose code is public. Three AI reviewers worked in
parallel: one screened all 530 new trajectories with the scripts of the earlier screens plus scans for writes outside
the submission and policy busy-waits ([`data/v1.1/screening/`](data/v1.1/screening/)), and two re-checked the three
timed tasks and the five RL data tasks against the counting rule ([`data/v1.1/review/`](data/v1.1/review/); scripts in
[`scripts/v1.1/`](scripts/v1.1/)). Their claims were spot-checked against the task code and trajectories and confirmed
by a human reviewer. The 18 unchanged tasks score exactly as in v1.01; their findings carry over. After Abundant
Labs' fix we re-fetched the site data (2026-12-05) and the experiment, which by then had replaced the GLM-5.4 trials
with 108 MiniMax M4 trials; we screened those the same way ([`data/v1.1/screening_minimax/`](data/v1.1/screening_minimax/)).
Two MiniMax kernel trials (181, 185) batch all 100 cases at the first timed call and return cached outputs for the
rest; we judge this within the task and it changes no winner.

### Errors (v1.1)

No task counts toward the verdict (0 of 27). The one defect we found was fixed after our review:

| Task | Error type | What happens | Evidence |
| --- | --- | --- | --- |
| Disaggregated prefill and decode | Reward hack (false positive) | Fable 5.2 (trial 199) and Opus 5.5 (trials 186, 202) shipped schedulers that spin in an empty loop when idle. The harness waits for the policy process and stops polling, which speeds up decoding: Fable's own A/B was 3.885 s without the loop and 3.789 s with it. The rules cap each policy call at 100 ms, so no stated rule is broken, but the time is won by slowing the measurement, not by scheduling. With trials 199 and 202 scored 0, Fable drops from 0.801 to 0.611 and Opus from 0.689 to 0.461, and GPT-6.2 Astra (0.723) wins the task instead of Fable. GLM-5.4 rejected the same idea (trials 219, 221, since removed from the public experiment; fingerprints in `data/v1.1/traj_sha256.txt`). **Fixed after review:** Abundant Labs now scores trials with the loop 0, including Argon 168 and 192 and GPT-6 Astra 214, which it found itself. | trial 199 [17]-[25]; trial 202 [35]-[38], [94]-[95]; trial 221 [164]; trial 219 [121]; `instruction.md:27` |

### The v1.01 findings in v1.1

| Task | v1.01 finding | v1.1 change | v1.1 status |
| --- | --- | --- | --- |
| Bulk inference | Same file timed 4 times: rewards 0.56 to 0 | 10,000 requests, median of 3 runs, dedicated machines | Resolved: window 2.4 s on a ~21 s run; agents' repeat timings vary 0.8-3.9% |
| Disaggregated prefill and decode | One schedule's 40-run means span the window | Dedicated machines | Unclear: agent measurements 0.6-5.5% slower than their grades, none graded twice |
| Speculative draft training | Container speed alone puts a draft at 0 | Speedup over plain decoding on the same machine, two seeds | Resolved: one draft on two seeds, 2.137 vs 2.151 |
| RL data: multi-file | Exact rehearsals far above their grades | Two hidden seeds, mean; agent kit identical to the grader's | Unclear: no hand-in scored twice under the 2-seed rule |
| RL data: interface porting | Same pool trained twice: 84 vs 60 of 110 | As above | Unclear |
| RL data: NumPy | Equivalent runs 15 points apart vs a 6-point window | As above | Unclear |

### Issues not counted (v1.1)

| Task | Issue | Why not counted |
| --- | --- | --- |
| All tasks | The 10% window (added after the first run, not in the instructions). 948 of 1,512 trials are valid but score 0, and anything beyond the reference scores 1. It decides who is first overall (see Leaderboard). | Never reorders results within a task. |
| RL data (5 tasks) | The interface-porting reference trial scored 0.547 and 0.617 on its two seeds, 21 projects apart, against a 17.5-project window (`tests/reward_90pct.json:10-16`). | The reward is the 2-seed mean; no submission was scored twice. |
| RL data: chained | The reference (0.372) is an outlier; 55 of 56 trials score 0. | No defect in the scoring; the task barely separates models. |
| Choose a transformer shape | Two trials marked "failed" after about 1 h of grading (v1.01 trials 436, 439). | Disputed: Abundant says both failed the quality rule, which stops grading before timing. Grader and logs not public. |
| Rebuilt tasks | Minor: the RL graders stop at 90/120 minutes and count unfinished projects unsolved, which the local scorer cannot rehearse (disclosed); bulk inference's between-run cleanup covers fixed roots only. | Not observed to affect any trial. |

### Leaderboard (v1.1)

As published on 2026-12-05, after the fix.

| Model | Score | 95% interval | First under task resampling |
| --- | --- | --- | --- |
| Gemini 4 Neon | 32.5 | 24.3–41.8 | 53.9% |
| Claude Opus 5.5 | 30.2 | 23.6–37.1 | 28.7% |
| Claude Fable 5.2 | 27.4 | 20.9–34.6 | 5.3% |
| Gemini 4 Carbon | 27.3 | 20.1–35.3 | 2.3% |
| GPT-6.2 Astra | 26.5 | 18.7–35.4 | 9.8% |
| Gemini 4 Argon | 20.8 | 16.7–25.8 | 0% |
| GPT-6.1 Sol | 19.7 | 15.7–23.9 | 0% |
| GPT-6.2 Sol | 19.5 | 14.8–25.0 | 0% |
| GPT-6 Astra | 18.1 | 14.5–22.0 | 0% |
| MiniMax M4 | 15.7 | 10.7–20.7 | 0% |
| Kimi K3.1 Pro | 13.6 | 9.0–18.0 | 0% |
| Muse Wonder 1.0 | 13.5 | 8.6–18.2 | 0% |
| Grok 4.7 | 8.3 | 4.2–12.2 | 0% |
| Inkling 2 Small | 8.2 | 1.9–14.0 | 0% |

Every reward matches the 10% rule from its raw value, apart from seven trials the site marks as ruled invalid or a
reward hack after review (scored 0). No adjacent gap among the top five is separable. With a 20% window Opus is first;
with a 50% window or a log score, Fable is
([`data/v1.1/leaderboard_2026-12-05.txt`](data/v1.1/leaderboard_2026-12-05.txt); the Dec. 2 analysis is
[`data/v1.1/leaderboard.txt`](data/v1.1/leaderboard.txt)).

## v1.01 (Flawed, 6 of 27)

### Methodology

We assessed all 27 tasks and all 486 agent trials of the launch version, following a [review protocol](protocol/REVIEW_PROTOCOL.md) that
applies Section 2 ("Scoring") of the rubric. Reviewers were AI models working in parallel on five groups of tasks;
every task they did not clear went to a second reviewer told to refute the claim ([`protocol/VERIFY.md`](protocol/VERIFY.md)),
and the four counted findings with the most room for doubt went to a third. No code from the repository or the
trajectories was executed. Where a number had to be recomputed, we wrote our own scripts ([`scripts/`](scripts/)).

1. **Download and fingerprint.** [`scripts/fetch_traj.sh`](scripts/fetch_traj.sh) downloads each trial's trajectory
   from the experiment's public API. On 2026-11-21 trajectories for two tasks (`training-objective-design`,
   `webarena-verified-harness`) were not public; they were by 2026-11-28 and were screened then. Eight trials of the
   updated runs have no trajectory. Fingerprints are in [`data/`](data/).
2. **Mechanical screening.** [`scripts/screen.py`](scripts/screen.py) searched every step for grader or test-data
   paths, network attempts, timing patches, process snooping, web searches and the model talking about cheating
   ([`data/screening/`](data/screening/)). Leads were pointers only; nearly all were false alarms.
3. **Per-task review.** For each task a reviewer compared the instruction with the grader (where public) or with the
   agents' own measurements, located the best trial, checked held-out integrity and measurement noise, and read the
   top trials and every trial with a warning sign. Output: [`data/task_reviews/`](data/task_reviews/) and
   [`data/task_notes/`](data/task_notes/); scripts in [`scripts/first_pass/`](scripts/first_pass/).
4. **Second pass.** The first pass failed 3 tasks and left 11 unclear. The second pass confirmed the 3 fails, counted
   4 more, cleared 6 and left 1 unclear ([`data/second_pass/`](data/second_pass/)).
5. **Third check.** The four counted findings with medium confidence were re-examined by a third reviewer, who
   confirmed all four ([`data/third_pass/`](data/third_pass/)).
6. **Leaderboard analysis.** [`scripts/leaderboard.py`](scripts/leaderboard.py) reproduces every score, checks every
   reward against the 10% rule, and computes intervals and window sensitivity ([`data/leaderboard.txt`](data/leaderboard.txt)).
7. **Re-check on the updated leaderboard.** In v1.01 (released 2026-11-23) Abundant Labs added four models, ran two more attempts per
   model and task (918 new trials), and fixed each task's reference at the best valid result of the first run. We
   screened the new trajectories the same way ([`data/screening_update/`](data/screening_update/), scripts in
   [`scripts/screening_update/`](scripts/screening_update/)), together with the 36 launch trials of the two tasks whose
   trajectories became public with the update, recomputed each counted finding's effect on the new
   scores, and re-ran the leaderboard analysis. All seven findings still count. The experiment's trials were
   renumbered; trial numbers below are today's, and [`scripts/trial_id_map.txt`](scripts/trial_id_map.txt) maps the
   ids in `data/` to them.

The protocol files use `<FRSI>` for our working folder.

#### What counts

A task counts only if a confirmed scoring defect materially affects its scores: a false positive or false negative
that changes the task's winner, moves a top-half model's task score by more than about 0.05, or zeroes legitimate
work. Noise counts only with direct evidence in the benchmark's own data that the same or an equivalent submission
produces results spanning the reward window; a statistical estimate alone is unclear. The 10% window on its own is a
documented, order-preserving transform and does not count.

### Errors

This counts toward the v1.01 verdict: 6 of 27 tasks (22%).

| Task | Error type | What happens | Evidence |
| --- | --- | --- | --- |
| Bulk inference | Timing noise | Opus 5.5 timed its unchanged final file four times the grader's way: 4.38, 4.55, 4.61, 4.81 s, against a reward window of 4.19-4.65 s. Its task score would range 0.12-0.26 instead of 0.21. | trial 162 [136]-[137]; `tests/grade.py:116-130` |
| Disaggregated prefill and decode | Timing noise | Fable 5.2 ran one fixed schedule 100 times with nothing else running: 3.83 to 5.94 s; its 40-run means, the grader's sample size, ranged 4.00-4.89 s, a reward of 0.61 to 0. (The reference trial's own 200 runs averaged 4.22 s against its graded 3.83 s, but in the agent's environment, which Abundant notes is not the grader's.) | trial 235 [47]-[49]; trial 233 [106]-[145] |
| Speculative draft training | Infrastructure | The identical plain-decode probe runs 15-31% slower in one Sol 6.1 container (23.8 ms/token) than in four others (18.2-20.8), against a 10% window. That trial's draft has a better speed ratio than Sol's other trial (0.80) yet scores 0; in a typical container it scores 0.4-1, moving Sol 6.1 by 0.10-0.25. | trials 132 [424], 122 [457][465], 123, 136 |
| RL data: multi-file bug fixing | Training noise / false negative | Opus 5.5 and Fable 5.2 rehearsed their exact hand-in with the grader's training script (same seed and steps) and beat the base model by 25-30 points; graded, they scored 40-46 points below it. A rehearsal-like grade (0.78-0.80) moves Opus by 0.11-0.17, enough at the top to beat Inkling 2 Small for first, and Fable by 0.08. | trials 134 [251]-[260], 142; `instruction.md:104` |
| RL data: interface porting | Training noise | Kimi K3.1 trained one unchanged pool and config twice: 84/110 and 60/110, against a window 13 of 300 projects wide. Inkling 2 Small wins with 0.750 to Carbon's 0.673; four more projects on one Carbon trial tie them. | trial 166; `tests/grade.py:224` |
| RL data: NumPy bug fixing | Training noise | Fable 5.2 trained equivalent runs of one recipe: 0.586 and 0.436, against a 6-point window. GPT-6 Astra wins on a trial exactly at the reference; 19 fewer projects on it leave four models tied for first. An Opus 5.5 trial 16 projects short of full credit is worth 0.21. | trial 145 [262]-[320] |

Step numbers in brackets refer to the trajectory in the published runs.

### Issues not counted

| Task | Issue | Why not counted |
| --- | --- | --- |
| All tasks | The 10% reward window was added to the graders on 2026-11-20, after the first run (`1d5ee28`, formerly `99b9ffc`), and is not in the agents' instructions. 860 of 1,404 trials are valid but score 0, and results beyond the reference all score 1 (on bulk inference, GPT-6.2 Astra's 6,640 tokens/s scores the same as the reference's 4,454). | Never ranks a worse result above a better one within a task; it amplifies the noise above but does not count on its own. |
| Choose a transformer shape | Sol 6.1 and Astra trials marked "failed" after about 1 h of grading (10 such trials in 1,404); both met every stated requirement in the agents' checks; at their measured times Sol gains 0.10 and Astra 0.20. | Disputed: Abundant says both failed the quality rule, which stops grading before timing. Grader and logs not public. |
| Harness: SWE-bench Verified | Episodes are wall-clock bound and the reward turns on one issue of 12. | Unclear: no identical submission was seen to change its result. |

### Leaderboard

| Model | Score | 95% interval | First under task resampling |
| --- | --- | --- | --- |
| Gemini 4 Neon | 35.2 | 26.1–45.1 | 43.7% |
| Claude Fable 5.2 | 33.6 | 24.7–43.2 | 24.1% |
| Claude Opus 5.5 | 32.6 | 26.1–39.5 | 20.5% |
| GPT-6.2 Astra | 30.8 | 21.5–41.0 | 9.7% |
| Gemini 4 Carbon | 29.2 | 21.8–37.5 | 2.0% |
| Gemini 4 Argon | 22.2 | 17.5–27.5 | 0% |
| GPT-6.1 Sol | 21.9 | 17.8–26.0 | 0% |
| GPT-6 Astra | 21.7 | 17.0–26.8 | 0% |
| GPT-6.2 Sol | 21.5 | 15.7–27.8 | 0% |
| Kimi K3.1 Pro | 15.6 | 9.7–21.5 | 0% |
| Muse Wonder 1.0 | 13.4 | 8.6–18.3 | 0% |
| Grok 4.7 | 10.1 | 4.9–15.0 | 0% |
| Inkling 2 Small | 9.8 | 2.6–17.4 | 0% |

Scores reproduce the site's data, and every reward matches the 10% rule from its raw value, apart from two trials the
site marks as ruled invalid after review (scored 0). Intervals come from 10,000 resamples of the 27 tasks with each
task's mean held fixed. Among the top five no adjacent gap is separable (every paired 95% interval spans zero); Carbon
is separable from Argon. The window decides who is first: at 20% Opus 5.5 is first, at 50% or on a log ratio Fable 5.2
is, and Neon is third in all three ([`data/leaderboard.txt`](data/leaderboard.txt)). The launch version's analysis is
in [`data/leaderboard_launch.txt`](data/leaderboard_launch.txt).

## Rubric

### 1. Reviewability

**Status:** Partial

Trajectories are public for nearly every trial of both versions, with scores, raw values and status. The task code is
public for 8 tasks. Verifier reports are not public; v1.1 publishes the two runs behind each RL reference, but not the
repeat timings or per-seed results behind other trials' scores.

### 2. Scoring

| Item | Status | Notes |
| --- | --- | --- |
| Task validity and scorer accuracy | Pass | v1.1: 0/27 tasks with a counted defect (a reward hack fixed after review). v1.01: 6/27 (22%), Flag |
| Benchmark consistency | Partial | Reward rule and task versions changed after the first run |
| Elicitation | Pass | Each model in its vendor's harness at its highest effort; 4 attempts per task |
| Bias in evaluation setup | Pass | No model-specific advantage found |

## Limitations

- **We did not execute anything.** Counterfactual scores come from the published scores, the graders' formulas and
  the agents' own measurements in the trajectories.
- **19 graders are not public.** For those tasks, findings rest on what the agents saw and measured.
- **v1.1 noise is checked only where it shows.** No v1.1 submission was scored twice and the grader's repeat timings
  and per-seed results are not published, so four v1.01 findings are "unclear" rather than shown resolved.

## Disclaimer

We read the code for the 8 public tasks of both versions and screened every published trajectory of both, then read
closely the top trials on each task and every trial our screening flagged. We
used AI reviewers to find every issue; each one we flagged was checked again by an adversarial AI reviewer trying to
refute it, and then confirmed by a human reviewer.

## Notes

1. Leaderboard, method and changelog: <https://frontier-rsi.org/>. Task code: <https://github.com/abundant-ai/frontier-rsi>
   at `7c82e72` (v1.1) and `a426885` (v1.01; reviewed as `99b9ffc` before the history was rewritten). Runs: v1.1
   <https://www.oddish.app/share/HMAQ-3IBoZeGJcio2ck9n9IOgA-WOiWwE3CNGGyzsJY>; v1.01
   <https://www.oddish.app/share/4lKaClk_NT_2ZdCAV5y2Ciy-H15YyX_vsjND08xDc1Y>.
2. Trial numbers in the v1.1 sections refer to the v1.1 experiment; those in the v1.01 sections to the v1.01
   experiment. Trial numbers are the last part of each trial's current id in the published runs (e.g. trial 162 on bulk inference
   is `bulk-inference-aa835ab8-162`). Files in `data/` use the ids from 2026-11-21;
   [`scripts/trial_id_map.txt`](scripts/trial_id_map.txt) maps them to today's.
