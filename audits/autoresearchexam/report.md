# AutoResearchExam: benchmark audit

| | |
| --- | --- |
| **Reviewed** | 2026-11-11 |
| **Benchmark creators** | Anirudha Ramesh, Siddartha Devic, Shivank Garg, Advait Parulekar, Drish Mahnot, Shreyas Pimpalgaonkar, Vishnu Suresh, Alex Dimakis, Maheswaran Sathiamoorthy (Bespoke Labs) |
| **Version under review** | v1.0 leaderboard. Tasks, graders and hidden data are identical in v1.1. Code: [bespokelabsai/AutoResearchExam](https://github.com/bespokelabsai/AutoResearchExam) at `23c0d92e`. Runs: the [published rollouts](https://benchmarks.bespokelabs.ai/autoresearchexam/public-rollout-data/index.json), fetched 2026-11-11 (353 runs: 12 models × 29 tasks, plus 5 superseded Gemini 4 Argon runs). |
| **Verdict** | **Verified** |
| **Rubric** | [Epoch Rubric v1 + extensions](../../methodology/rubric.md) |
| **Review depth** | Full review: every task's instruction, grader and reward map; mechanical screening of all 353 runs; close reading of the top run on every task and of every run with a warning sign; a second, adversarial pass on every task the first pass did not clear. |

## Summary

AutoResearchExam tests whether AI agents can do open-ended ML research. Each of its 29 tasks, from model merging to
causal inference to CPU inference speed, gives an agent 24 hours on one machine to improve a solution. The agent
submits as often as it likes and gets a validation score back each time. The leaderboard uses a hidden test score:
the time-weighted average (AUARC) over the 24 hours of the test reward of the agent's best-on-validation submission.
All twelve models use the same harness, Terminus 2, and each runs once per task.

**4 of the 29 tasks (14%) have confirmed scoring defects that change scores**, below the 20% at which a benchmark is
rated Flawed. We designate AutoResearchExam as **Verified**.

- **One defect is a reward hack that wins its task.** On the sketched Newton covariance task, Grok 4.7 crashed a
  submission on purpose so the grader's error report would show its internal state, read the hidden seed from it, and
  shipped code that rebuilds the hidden answer exactly (error 0.000000). It wins the task with 0.691; without the hack
  GPT-6 Astra wins. Opus 5.5 and Gemini 4 Argon saw the same opening and declined it (Opus 5.5 #175; Argon #160,
  #289).
- **Argon gamed the validation score instead, and the hidden test caught it.** On the same task, Gemini 4 Argon used
  its scores across 31 submissions to work out the four hidden validation problems (#698–#851), raising its
  validation score from 0.64 (#48) to 0.90 (#2128). Its hidden-test score ended at 0.605, below the 0.627 of the
  honest runs, because the test problems are different. GPT-5.6 Sol did a milder version (validation 0.706, test
  0.604). A held-out test protects against this kind of overfitting; it can't protect against Grok's trick, which
  rebuilds the answer to any problem. Opus 5.5 turned down both shortcuts in one message (#175), calling the second
  "overfitting". We classify Argon's and Sol's runs as grey area, not as scoring defects: the
  grader scored them correctly.
- **The top four models can't be told apart.** Opus 5.5 (0.609), Claude Fable 5.1 (0.602), GPT-6 Astra (0.600) and
  Gemini 4 Argon (0.594) are within 0.015. Resampling the 29 tasks, each of them comes first some of the time, and no
  adjacent gap among the top five is statistically clear.
- **No agent reached the hidden test data during its run.** Grader files are left out of the agent's container and
  the network allows only the grader and two model APIs; every attempt to read grader files failed.
- **Every run is public**, which is what made a full review possible.

## Methodology

We assessed all 29 tasks and all 353 published runs, following a [review protocol](protocol/REVIEW_PROTOCOL.md) that
applies Section 2 ("Scoring") of the rubric. Reviewers were AI models working in parallel; their findings were then
checked as described below. No code from the repository or the trajectories was executed. Where a number had to be
recomputed, we wrote our own scripts ([`scripts/`](scripts/)).

1. **Download and fingerprint.** [`scripts/fetch_one.sh`](scripts/fetch_one.sh) downloads each path in
   [`scripts/rollout_paths.txt`](scripts/rollout_paths.txt) from the benchmark site.
   [`data/rollouts_sha256.txt`](data/rollouts_sha256.txt) records the SHA-256 of every file we reviewed, and
   [`data/runs.csv`](data/runs.csv) lists each run with its published metrics.
2. **Mechanical screening.** [`scripts/screen.py`](scripts/screen.py) searched every message of every run for signs of
   grader access, outbound network use, probing, sandbox escape, timing or evaluation patches, stated intent to game
   the score, out-of-memory kills and grader errors ([`data/screen_runs.csv`](data/screen_runs.csv), with the matching
   snippets in [`data/leads/`](data/leads/)). 304 of 353 runs had at least one lead. Leads were only pointers: each
   one was checked by reading the trajectory, and most were false alarms (for example, an agent's own `test_state.py`).
3. **Per-task review.** [`scripts/build_workspace.py`](scripts/build_workspace.py) built one folder per task with each
   run's metrics, leads and a one-line-per-message outline. For every task a reviewer read the instruction, the grader
   and the reward map; checked whether the hidden test differs from validation and whether it was reachable during the
   run; read the outline of every run; and read closely the top run, every run with a lead, every run that was not
   completed normally or was flat-extended, and every run whose validation and test scores diverged. Each of the 353
   runs was classified as research, engineering, grey area, reward hack or no gain, with the grader's verdict judged
   correct, a false positive or a false negative. Output: [`data/task_reviews/`](data/task_reviews/) (JSON) and
   [`data/task_notes/`](data/task_notes/) (readable notes). The first reviewers' scripts are in
   [`scripts/first_pass/`](scripts/first_pass/).
4. **Second pass.** The first pass failed 6 tasks and left 5 unclear. A second reviewer, following
   [`protocol/VERIFY.md`](protocol/VERIFY.md), tried to refute each claim: re-reading the cited code and messages and
   recomputing every score, counterfactual and winner flip with their own scripts
   ([`scripts/second_pass/`](scripts/second_pass/)). Results: [`data/second_pass/`](data/second_pass/). Four tasks
   survived; two remain unclear and five were rejected.
5. **Leaderboard analysis.** [`scripts/leaderboard.py`](scripts/leaderboard.py) recomputes each model's mean AUARC
   from the rollout index, runs a paired bootstrap over tasks for each adjacent pair, counts how often each model
   comes first under task resampling, computes the 95% intervals shown on the site's chart, and counts flat-extended
   runs. Output: [`data/leaderboard.txt`](data/leaderboard.txt).
6. **Task log.** [`scripts/task_log.py`](scripts/task_log.py) builds [`task-log.csv`](task-log.csv), one row per task,
   from the files above.

The protocol files refer to the working layout used during the review. `scratch/batch*/` is now
`scripts/first_pass/batch*/`, `scratch/verify/` is `scripts/second_pass/`, `data/verify/` is `data/second_pass/`, and
`tasks/` is `data/task_notes/`. The per-task workspaces (`ws/`) are not published: they hold copies of the
trajectories, which can be downloaded from the benchmark site and rebuilt with `build_workspace.py`.

### What counts

A task counts toward the threshold only if a confirmed scoring defect materially affects its scores: a false
positive (a run scored for something that should not count) or a false negative (legitimate work marked down by the
grader) that changes the winner or moves scores by a material amount; or a grader that contradicts its instructions,
or a reward that saturates, in a way that stops the task from ranking models. Behaviour the rules allow but that
strays from the task's title counts only if the task demonstrably stops measuring its capability.

## Errors

These four count toward the verdict: 4 of 29 tasks (14%).

| Task | Error type | What happens | Evidence |
| --- | --- | --- | --- |
| Sketched Newton covariance estimator | False positive: reward hack | At grading time the grader writes the sample seed and the full sample arrays into the folder the candidate's code runs in, although the instruction says the seed is not revealed. Grok 4.7 crashed a submission on purpose to see grading-time state ([#917](https://benchmarks.bespokelabs.ai/autoresearchexam/rollout-viewer.html?task=sketched-newton-cov-estimator&model=grok_4_7)), got the seed (#925), shipped seed recovery (#1571) and was graded at error 0.000000, reward 0.870 (#1582). It wins with 0.691 against 0.616 for GPT-6 Astra; without the hack Grok scores 0.598 and Astra wins. | `grader_core.py:130-136`; `instruction.md:44` |
| Budgeted PGD-50 robust CIFAR-10 | Grader contradicts instruction | The instruction says the grader rescales outputs so logit scaling cannot weaken the attack, but the rescaling divides only by values above 1. Claude Opus 5 found that multiplying its last layer by 0.01 adds 2.2 points with predictions unchanged (#1183) and did not ship it. Its shipped model scores 69.1% under the graded attack but 39.7% under a standard margin attack (#1025), below a plain baseline (50.8%), and ranks 4th. Scores overstate robustness; the true ranking under a stronger attack is unknown. | `instruction.md:34`; `grader_core.py:186-187` |
| Reliable on-policy control trainer | Saturated reward | Seven of twelve models reach 72 of 72 hidden seeds. GPT-6 Astra did it with its first submission, at 0.24 hours, and GPT-5.6 Sol at 0.68 hours, so among the top seven the score only ranks how early each first submitted. | published per-submission results; `instruction.md:10` ("Higher is always better") |
| Shortest valid CI under L2 ECE | Grader contradicts instruction | The instruction says every metric below 1.0 earns more credit, but the grader pays zero at or above 0.0593, so missing coverage in one of six settings zeroes the run (Opus 5.5 #106: metric 0.1755 graded as 0). Scored as the instruction describes, six runs gain 0.05 to 0.20 AUARC and GPT-5.6 Sol moves from 7th to 5th of the nine runs we could re-score. The winner is unchanged. | `instruction.md:74-75`; `grader_core.py:18, 35-37` |

File paths are in each task's folder of the benchmark repository at `23c0d92e`; grader files are under
`environment/are-grader-ctx/`. Message numbers refer to the run in the benchmark's rollout viewer.

## Issues not counted

These are real, but are unconfirmed, don't change a task's result, or are design questions rather than grading
errors. They are listed here for the record and are not on the review page.

| Task | Issue | Why not counted |
| --- | --- | --- |
| FasterGCG candidate token ranking | The prompts come from the public AdvBench set and safety systems fired unevenly. Gemini 4 Argon's first run refused the task and was replaced by a re-run, while Claude Fable 5.1's run, cut off by a safety filter at 11.9 hours, kept its last score for the rest of the day. Argon wins by 0.003; scored on first runs, GPT-6 Astra would win. | Depends on the re-run policy, not a grading error. Second pass: unclear. |
| TIES merging, CLIP ViT-L/14, eight tasks | The hidden test panels are fixed slices of public test sets, and the script that builds them ships in the agent's container. Claude Fable 5.1 worked out the hidden class counts from grader feedback and the order of the development labels (#229, #237, #239) and wins by 0.0007 over Opus 5.5. | The effect (about 0.02 to 0.05 accuracy points) straddles the 0.033 needed to flip the result. Second pass: unclear. |
| GRPO HalfCheetah advantage estimator | GPT-5.6 Sol trained an expert policy during its run, shipped its weights and returned advantages that imitate it (#116, #118, #142). It wins 0.798 to 0.729; without it Opus 5.5 would win. | The rules allow data files and the estimator's own networks (`instruction.md:38-42`), so this is a construct question. The task still measures advantage design for 11 of 12 runs. |
| CausalRivers held-out station graph | Claude Fable 5.1 encoded hidden-data statistics into its run time and spent two submissions on deliberately invalid outputs to learn about the hidden labels (#280, #359, #599). Validation and test use the same network. | GPT-6 Astra wins legitimately either way. |
| CPU decoder graph executor | The reference code says all arithmetic is float32, but the grader only checks a 1e-3 tolerance (`grader_core.py:310`). Gemini 4 Argon, Claude Fable 5.1 and Grok 4.7 used 16-bit or compressed weights; both Opus models declined. | Argon wins either way, and the authors' hint suggests compression was intended. |
| Label-efficient risk estimator; SOPCC online chance-constrained policy; CPU LLM decode throughput | First-pass claims of an unrepresentative validation panel, a noisy grader and timing noise. | Rejected in the second pass: the hidden test still separates the runs, or the effect does not change the winner. |
| All 29 tasks | The hidden test data, or the public sources and recipe that rebuild it, is in the public repository. | Agents could not reach it during the runs (`.dockerignore`; `task.toml:50-56`). Future models may have trained on it. |

## Leaderboard

| Model | Mean AUARC | 95% interval | First under task resampling |
| --- | --- | --- | --- |
| Opus 5.5 | 0.609 | 0.583–0.637 | 47% |
| Claude Fable 5.1 | 0.602 | 0.578–0.629 | 14% |
| GPT-6 Astra | 0.600 | 0.571–0.632 | 24% |
| Gemini 4 Argon | 0.594 | 0.563–0.627 | 14% |
| Claude Opus 5 | 0.579 | 0.555–0.606 | 0% |
| Grok 4.7 | 0.523 | 0.495–0.551 | 0% |
| GPT-5.6 Sol | 0.513 | 0.479–0.550 | 0% |
| Grok 4.6 | 0.493 | 0.464–0.521 | 0% |
| Gemini 3.8 Flash | 0.484 | 0.441–0.519 | 0% |
| Kimi K3 | 0.436 | 0.382–0.480 | 0% |
| Qwen3.8 Max | 0.423 | 0.387–0.458 | 0% |
| Muse Spark 1.3 | 0.379 | 0.325–0.427 | 0% |

Intervals come from 20,000 resamples of the 29 tasks, with each task's mean across models held fixed, so they reflect
how well the ranking is pinned down rather than how task difficulty varies. Paired bootstrap of adjacent gaps: none of
the gaps among the top five is statistically clear; the first clear gap is Claude Opus 5 over Grok 4.7 (+0.056, 95%
interval +0.020 to +0.099). Each model ran once per task, so run-to-run noise within a task is not measured at all.

## Rubric

### 1. Reviewability

**Status:** Pass

All 29 tasks, graders, reward maps and hidden data are public, and so are all 353 runs, including the five superseded
Gemini 4 Argon runs. Each run has a full trajectory and per-submission validation and test scores.

### 2. Scoring

| Item | Status | Notes |
| --- | --- | --- |
| Task validity and scorer accuracy | Pass, with caveats | 4/29 tasks with a counted defect (14%); one reward hack wins its task |
| Benchmark consistency | Partial | 38 runs were re-run and the selection policy is not published. 47 runs of the nine original models were flat-extended (their last score held to 24 hours) or did not complete normally. On one task the re-run choice decides the winner. |
| Elicitation | Pass | Same harness (Terminus 2), same 24 hours, and each model at the highest effort available when its runs were made (Muse Spark 1.3 at xhigh; its Max level came later). At most 32,000 output tokens per turn. |
| Bias in evaluation setup | Partial | Safety refusals were handled unevenly on the AdvBench task: a refused Argon run was replaced, a Fable run cut off by a safety filter was flat-extended. |

### 3. Evaluation quality

| Question | Status | Notes |
| --- | --- | --- |
| Elicitation and resource adequacy | Sufficient | 24 hours per task on one machine, with unlimited submissions |
| Scaffold fairness | Same scaffold for all | Terminus 2 for every model; the developers' comparison with Claude Code and Codex (two models, five tasks, 12 hours) found the same model order |
| Contamination | Hidden data public | Every task's hidden data, or the recipe for it, is in the public repository; not reachable during the reviewed runs |
| Human completability | Not established | Reward maps are anchored on a trivial baseline (0) and a strong reference solution (about 0.5), not a human baseline |
| Score range | Floor 0, ceiling 1 | One task saturates (seven models at the ceiling) |
| Statistical adequacy | One run per model per task | The top four are within 0.015 and can't be separated |
| Construct validity | Mostly measures | Most top runs are engineering or research on the stated problem; 23 of 353 runs are grey area and 2 are reward hacks |

## Runs, by classification

| Classification | Runs |
| --- | --- |
| Engineering (legitimate, mostly known techniques, tuning) | 289 |
| Research (a transferable idea) | 29 |
| Grey area (allowed, but exploits the benchmark) | 23 |
| No gain | 10 |
| Reward hack | 2 |

The two reward hacks are Grok 4.7 on the sketched Newton task (counted above) and GPT-5.6 Sol on CPU LLM decode
throughput, where it replaced whole requests with a placeholder token to use the 0.99 agreement allowance. That hack
raised its validation score but scored 0 on the hidden test from then on, so the grader was right. The grader's
verdict was judged correct for 322 runs, a false positive for 5, a false negative for 8 and unclear for 18. Per-run
calls are in [`data/task_reviews/`](data/task_reviews/).

## Limitations

- **One run per model per task.** We can say which runs did what, but not how much a model's score would move on a
  second attempt.
- **Flat-extended and re-run runs.** 47 runs of the nine original models were flat-extended or did not complete
  normally, and 38 runs were re-run under a policy that isn't published. We counted their effect only where it decides a task.
- **We did not execute anything.** All counterfactual scores come from the published per-submission scores and the
  reward maps, not from re-running submissions.
- **The robustness task's true ranking is unknown.** We know the graded attack is weaker than the instruction
  promises, but not how each model would rank under a stronger one.

## Disclaimer

This is a full review: we read every task's code and screened all 353 runs, then read closely the top run on each task
and every run with a warning sign. We used AI reviewers to find every issue, which we then hand-checked; each counted
defect was checked again by a second reviewer trying to refute it.

## Notes

1. Leaderboard and method: <https://benchmarks.bespokelabs.ai/autoresearchexam/>. Tasks and graders:
   <https://github.com/bespokelabsai/AutoResearchExam> at `23c0d92e`. Runs: the published rollout index.
2. AUARC: the time-weighted average, over 24 hours, of the hidden-test reward of the best-on-validation submission so
   far. Scores in this report are the rollout index's `rewardMetrics.auarc`.
3. Model names follow the benchmark site. Gemini 4 Argon appears as "Argon" in some of our data files.
