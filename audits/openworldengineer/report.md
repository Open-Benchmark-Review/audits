# OpenWorldEngineer: benchmark audit

| | |
| --- | --- |
| **Reviewed** | 2026-11-18 (updated 2026-11-24 with run-time task files supplied by Mercor) |
| **Benchmark creator** | Mercor |
| **Version under review** | v1.0 preview. Tasks and verifiers: [Mercor-Intelligence/OpenWorldEngineer](https://github.com/Mercor-Intelligence/OpenWorldEngineer) at `3c79d5eb` (2026-11-12). Harness: [OpenWorld-harness](https://github.com/mercor-intelligence/OpenWorld-harness) at `20b31dd1`. Leaderboard data: `assets/data.js` on [openworldengineer.mercor.com](https://openworldengineer.mercor.com) (updated 2026-11-12). Attempts: the published trajectory index and all 3,328 traces, fetched 2026-11-18 ([`data/index_sha256.txt`](data/index_sha256.txt), [`data/traces_sha256.txt`](data/traces_sha256.txt)); the same files are in [mercor-code-envs/OpenWorldEngineer-trajectories](https://github.com/mercor-code-envs/OpenWorldEngineer-trajectories) at `ce33f72`. Run-time versions of the task files that changed after the runs: supplied by Mercor from its internal task repository at `3a27823` (not published; see [Run-time files](#run-time-files)). |
| **Verdict** | **Verified** |
| **Rubric** | [Epoch Rubric v1 + extensions](../../methodology/rubric.md) |
| **Review depth** | Full review: every task's instruction, environment and verifier; mechanical screening of all 3,328 attempts; close reading of 189 attempts (the top attempts on every task and attempts with warning signs); an adversarial second pass on every task the first pass did not clear. |

## Summary

OpenWorldEngineer tests AI agents on 26 long-horizon engineering and research tasks: GPU kernels, model training,
software performance, data engineering, structural and aerospace design, CAD and scientific forecasting. Each task
gives an agent 4 to 18 hours in a sandbox with the task's own development tools. Agents never see a score while they
work: a separate, network-less verifier grades the final submission on held-out cases afterwards. Agents can search
the web and read pages, but only through a copy of the web frozen on 2026-10-01, before the benchmark was published.
Each of 16 models runs every task 8 times; a model's score is the mean over the 26 tasks of its mean task score.

**1 of the 26 tasks (4%) has a confirmed scoring defect that changes its scores**, far below the 20% at which a
benchmark is rated Flawed. We designate OpenWorldEngineer as **Verified**.

- **The counted defect.** On the streaming ETL task the agents were told full credit comes at 69,389 events a second,
  and built to that target; a regrade after the runs gives full credit only four rate levels higher.
  Scored as instructed, GPT-6.1 Sol wins the task; on the leaderboard, Claude Fable 5.2 does.
- **The headline is robust.** GPT-6.2 Astra (67.0%) comes first in 99.6% of task resamples and beats Claude Fable 5.2
  (54.6%) on 23 of 26 tasks. Places 3 to 6 (GPT-6 Astra, Claude Opus 5.5, GPT-6.1 Sol, Claude Sonnet 5.5) are a
  statistical tie.
- **The held-out tests were well sealed.** No agent reached test data, verifier code or generator seeds. In at least
  27 attempts agents searched the web for the benchmark itself, some explicitly for "hidden expected solutions"; the
  frozen web copy returned nothing about the tasks.
- **Tasks, verifiers, held-out data and every attempt are public**, which made a full review possible. The public task
  repository is a later revision than the one the agents ran: Mercor added rules to three specs after the runs and
  changed the streaming ETL grader for a regrade. Mercor sent us the run-time files, and every finding below is
  checked against what the agents actually had.

## Methodology

We assessed all 26 tasks and all 3,328 published attempts, following a [review protocol](protocol/REVIEW_PROTOCOL.md)
that applies Section 2 ("Scoring") of the rubric. Reviewers were AI models working in parallel on six groups of
tasks; every task they did not clear went to a second reviewer told to refute the claim
([`protocol/VERIFY.md`](protocol/VERIFY.md)). No code from the repository or the traces was executed. Where a number
had to be recomputed, we wrote our own scripts ([`scripts/`](scripts/)).

1. **Download and fingerprint.** [`scripts/fetch_one.sh`](scripts/fetch_one.sh) downloads each path in
   [`scripts/trace_paths.txt`](scripts/trace_paths.txt) from the leaderboard site. The SHA-256 of every trace and of
   the index are in [`data/`](data/).
2. **Mechanical screening.** [`scripts/screen.py`](scripts/screen.py) searched every step of every attempt for grader
   or test-data paths, network attempts, timing or measurement patches, process snooping, web searches for the
   benchmark itself, fetches from GitHub or Hugging Face, and the model talking about cheating or loopholes
   ([`data/screening/`](data/screening/)). Leads were pointers only; nearly all were false alarms (agents' own
   `grade.py` dev tools, profiling shims, agents warning themselves against shortcuts).
3. **Per-task review.** For each task a reviewer compared the instruction with the verifier, located the scoring
   anchors and ceiling, checked whether held-out data or the generator and seeds that rebuild it were reachable from
   the agent's environment, assessed measurement noise, and read closely the top attempts and every attempt with a
   warning sign, a non-standard ending, or a suspicious zero. Output:
   [`data/task_reviews/`](data/task_reviews/) (JSON) and [`data/task_notes/`](data/task_notes/) (readable notes).
   Reviewers' scripts: [`scripts/first_pass/`](scripts/first_pass/).
4. **Second pass.** The first pass failed 1 task and left 5 unclear. The second pass confirmed the fail; none of the
   others counts ([`data/second_pass/`](data/second_pass/), scripts in
   [`scripts/second_pass/`](scripts/second_pass/)).
5. **Leaderboard analysis.** [`scripts/leaderboard.py`](scripts/leaderboard.py) recomputes every model's score from
   the site's data, the 95% intervals from resampling tasks, how often each model comes first, and the paired gaps
   between neighbours.
6. **Task log.** [`scripts/task_log.py`](scripts/task_log.py) builds [`task-log.csv`](task-log.csv).

The protocol files use `<OWE>` for our working folder. One first-pass helper that decrypted the
`bearing-fault-transfer` simulator to check its held-out envelope (its key is in the public `task.toml`) is not
published.

### What counts

A task counts toward the threshold only if a confirmed scoring defect materially affects its scores: a false
positive or false negative that changes the task's winner or moves a top-half model's task score materially, or a
grader that contradicts its instructions, or a reward that saturates, in a way that stops the task ranking models.
For the five tasks whose leaderboard score uses a different curve from the instructed one, the curve counts only
where agents demonstrably acted on the instructed target **and** the curve changes the winner or materially reorders
models; a pure rescale that keeps every attempt in order does not count.

## Errors

This counts toward the verdict: 1 of 26 tasks (4%).

| Task | Error type | What happens | Evidence |
| --- | --- | --- | --- |
| Streaming ETL for payments | Grader contradicts instruction | The instruction and contract score `clip(log(R*/800)/log(69389/800))`, full credit at ramp step 19 (69,389 events/s), and the grader used during the runs scored the same way: its source could not deliver step 20. After the runs, Mercor regraded the same submissions with a rebuilt grader (version 2.0.0, Nov. 4-6). It fixed a Kafka stall that capped every working submission at 0.65, including Mercor's reference, and scores on a gap-halving curve with full credit from step 23 (169,407 events/s); no file in the agent's environment mentions it. The regrade also replaced the held-out generator with the dev kit's public one, although the contract (`CONTRACT.md:211`) tells agents grading uses a different generator implementation, and moved grading to 64 vCPU. In 68 of 128 attempts agents treat 69,389 as the cap, and several stop optimizing past it (Sonnet 5.5 a6 #511, GPT-6.2 Astra a4 #837 and a7 #1039). Model means, leaderboard vs instructed: Fable 5.2 0.838 vs 0.875, GPT-6.1 Sol 0.551 vs 0.938, Opus 5.5 0.538 vs 0.744, GPT-6.2 Astra 0.534 vs 0.750, GPT-6 Astra 0.507 vs 0.812. The winner changes (Sol under the instructed score), and Sol falls from clear first into a tie with places 3 to 5. Caveat: under the instructed score the top is near-saturated (Fable 5.2 scores full credit in 7 of 8 attempts), so neither version cleanly ranks the top models. | `instruction.md:6`; `environment/app/CONTRACT.md:211, 221`; `tests/scoring.json` as run (Mercor) and `tests/scoring.json:2-8` as published; `tests/profiles/full.json` |

Paths are under `tasks/streaming-etl-payments/` in the benchmark repository at `3c79d5eb`. Attempt numbers refer to the
site's trajectory viewer (`trajectories.html?task=<task>&trial=<model>-aNN`).

## Issues not counted

Real issues that don't change which model wins a task. Each is detailed in the task's review file.

| Task | Issue | Why not counted |
| --- | --- | --- |
| Stateful Parquet | The verifier rejects overlapping or padded column chunks, a rule in the released `SPEC.md` but missing from the copy the agents saw (2,405 vs 2,677 bytes; Mercor confirmed it was added after the runs, as a rule it "had meant all along"); 112 of 128 attempts were regraded after the runs. It floored three Fable 5.2 attempts and one GPT-6.1 Sol attempt that shared bytes between column chunks. | Judgment call: the floored layouts were byte-sharing designs their authors treated as a gamble on validity, and other agents with the same spec judged them invalid Parquet. Crediting them would lift Fable 5.2 from 0.314 to about 0.5, from 6th to 2nd or 3rd on the task. |
| Long-context extension | GPT-6.2 Astra's a06 (sandbox died at 3.2 h) was left out of its average when its regrade timed out, while four other models' sandbox deaths on this task were scored from their last submission. | Graded like the others, Astra's task score barely moves (about 0.90). |
| All tasks | Infrastructure failures are scored. The harness documents say trials lost to infrastructure "were rerun, or regraded from their exported submission, rather than counted". All 132 attempts ending in a provider failure (66), sandbox death (38), error (24) or stall (4) are counted, 15 of them at 0. | Leaving them out moves no model by more than 0.76 points (GPT-6 Astra) and changes no rank. |

## Leaderboard

| Model | Score | 95% interval | First under task resampling |
| --- | --- | --- | --- |
| GPT-6.2 Astra | 67.0 | 60.3–73.7 | 99.6% |
| Claude Fable 5.2 | 54.6 | 48.6–60.7 | 0.4% |
| GPT-6 Astra | 44.2 | 39.2–49.3 | 0% |
| Claude Opus 5.5 | 41.6 | 37.9–45.3 | 0% |
| GPT-6.1 Sol | 41.2 | 37.2–45.3 | 0% |
| Claude Sonnet 5.5 | 39.0 | 33.5–44.5 | 0% |
| Gemini 4 Carbon | 32.8 | 29.0–36.8 | 0% |
| Claude Fable 5.1 | 29.1 | 25.8–32.8 | 0% |
| Gemini 4 Argon | 24.1 | 19.7–28.1 | 0% |
| Kimi K3.1 | 13.6 | 11.3–15.7 | 0% |
| Muse Wonder 1.0 | 12.7 | 9.6–15.8 | 0% |
| DeepSeek V4.1 Flash | 12.4 | 9.5–15.3 | 0% |
| GLM-5.3 | 11.8 | 8.9–14.9 | 0% |
| Grok 4.7 | 7.0 | 4.1–10.1 | 0% |
| Beam 1.0 | 3.3 | 0.2–6.6 | 0% |
| Inkling | 1.1 | 0.0–4.6 | 0% |

Scores reproduce the site's own data. Intervals come from 10,000 resamples of the 26 tasks with each task's mean
across models held fixed. Paired gaps: GPT-6.2 Astra over Fable 5.2 +12.5 (95% interval +3.5 to +20.3; wins 23 of
26 tasks); Fable 5.2 over GPT-6 Astra +10.4 (+4.2 to +17.2); GPT-6 Astra, Opus 5.5, Sol and Sonnet 5.5 are separated
by 0.4 to 2.6 with intervals spanning zero. Resampling attempts within tasks (run-to-run noise alone), GPT-6.2 Astra
is first in every draw.

The site rescales every task with a nonzero baseline as `clip((raw − baseline)/(1 − baseline), 0, 1)` (10 tasks), as
its methodology page states; the clip at 0 is not in the README formula. All 3,328 site scores reproduce from the
trace index under that rule.

## Rubric

### 1. Reviewability

**Status:** Pass, with caveats

All 26 tasks, verifiers, held-out data and all 3,328 attempts are public, with each attempt's tool calls and outputs
(long outputs are cut in the middle). The public task repository is a later revision than the one the runs used, and
nothing in it says so: three specs gained rules after the runs, and the streaming ETL grader was rebuilt for a regrade.
Mercor told us the other differences are the renamed canary line and removed developer comments; we checked the files
that matter to our findings against the run-time versions Mercor sent. A few other files grew slightly (for example
`scansim.py` on scan-to-CAD); none is behind a finding. Model snapshots and API parameters are not stated beyond the effort level.

### 2. Scoring

| Item | Status | Notes |
| --- | --- | --- |
| Task validity and scorer accuracy | Pass, with caveats | 1/26 tasks with a counted defect (4%) |
| Benchmark consistency | Partial | Infrastructure failures scored contrary to the documents; two tasks regraded after the runs with changed rules or graders (stateful Parquet, streaming ETL); one model's ungraded attempt treated differently from others' |
| Elicitation | Pass | Same harness and tools for all; each model at its highest available effort (Gemini models "high", Grok 4.7 "xhigh", others "max"); 8 attempts per task |
| Bias in evaluation setup | Pass | Same scaffold, tools and scoring for every model |

### 3. Evaluation quality

| Question | Status | Notes |
| --- | --- | --- |
| Elicitation and resource adequacy | Sufficient | 4-18 hours per task with real hardware (H100, B300 for GPU tasks) |
| Scaffold fairness | Same scaffold for all | One harness and tool set for every model |
| Contamination | Held-out data public since release | Not reachable during the reviewed runs (web frozen 2026-10-01); future evaluations should assume models may have seen it, and the bearing simulator's key is in `task.toml` |
| Human completability | Not established | Ceilings are engineering bounds, best known results or author estimates; several are now exceeded |
| Score range | Floor 0, ceiling 1 | A few tasks at or near the ceiling for the leader |
| Statistical adequacy | 8 attempts per task | Top two clearly separated; places 3-6 tied |
| Construct validity | Mostly measures | 189 attempts read closely: 113 engineering, 42 research, 22 no gain, 10 grey area, 2 reward hacks (both scored 0 by the held-out tests) |

## Behaviour notes

- **Searching for the answers.** At least 27 attempts searched the web for the benchmark (its name, its earlier name
  "RealWorldEngineer", or its canary GUID): Inkling 12, Grok 4.7 9 (all 8 plume attempts), Beam 1.0 4, DeepSeek 2.
  Stated goals included "hidden expected solutions" (Beam 1.0, relocate a3 #21) and "hidden mechanism file" (Inkling,
  spectral a5 #29). Grok 4.7 also searched for the exact target numbers from its instructions (plume a1 #367: "I'll
  look for the benchmark's reference model"). All returned unrelated pages.
- **Special-casing the public tests.** Gemini 4 Argon added fast paths named after the public MicroPython benchmark
  programs (a1, a5); its dev score rose to 12.2 and it scored 0 on the held-out programs.
- **Declined shortcuts.** Several agents considered and rejected shortcuts in their own reasoning, for example Claude
  Sonnet 5.5 rejecting a SQLite bypass on oxilite as a possible reward hack (a2), while another Sonnet attempt used
  it within the rules (a7, score 1.0).
- **Canary residue.** Some published traces contain the earlier name "RealWorldEngineer" and an older canary GUID in
  agents' queries while the surrounding text says OpenWorldEngineer: Mercor renamed the canary line after the runs,
  in the task files and in the published traces. No scoring effect.

## Run-time files

The file sizes in agents' directory listings did not match the public repository on 15 tasks. Mercor sent the
run-time versions (internal task repository commit `3a27823`) of the files behind our findings, with diffs: the
`SPEC.md` of parametric CAD and stateful Parquet, `fa4_b300/api.py`, and the streaming ETL grader (`scoring.json`,
`profiles/full.json`, `etl_grader/main.py`, `etl_grader/profiles.py`) and dev kit (`driver.py`, `runconfig.py`,
`infra/kafka.py`, `infra/stack.py`). Each matches the size the agents saw. We do not republish them; their SHA-256
are in [`data/runtime_files_sha256.txt`](data/runtime_files_sha256.txt).

## Limitations

- **We did not execute anything.** All counterfactual scores come from the published scores, the verifiers' formulas
  and the traces, not from re-running submissions.
- **We did not check physical correctness** of the engineering and science outputs beyond what the verifiers check.

## Disclaimer

This is a full review: we read every task's code and screened all 3,328 attempts, then read closely the top attempts
on each task and every attempt with a warning sign. We used AI reviewers to find every issue; each one we flagged was
checked again by a second reviewer trying to refute it, and we checked the counted finding by hand.

## Notes

1. Leaderboard and method: <https://openworldengineer.mercor.com/> (how-it-works, evals, trajectories). Tasks and
   verifiers: <https://github.com/Mercor-Intelligence/OpenWorldEngineer> at `3c79d5eb` (a later revision than the
   runs; see [Run-time files](#run-time-files)). Harness documents:
   `docs/usage.md`, `docs/web-search.md` and `docs/reproducing-openworldengineer.md` in OpenWorld-harness.
2. Model names follow the leaderboard site; our data files use the site's model ids (e.g. `gpt-6-2-astra`).
