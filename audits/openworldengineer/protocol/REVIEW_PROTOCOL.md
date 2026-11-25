# OpenWorldEngineer per-task review protocol

Each reviewer follows this protocol for every task in their batch. It applies Epoch AI's benchmark review rubric
(Section 2, "Scoring": false positives, false negatives, tasks that fail to measure the claimed capability) and asks
of each graded attempt: **is the score real engineering or research, or something that should not count?**

Paths below are relative to `OWE=<OWE>`.

## How OpenWorldEngineer works

- 26 long-horizon tasks (repo `$OWE/repo`, commit `3c79d5eb`; Harbor format). Each task: `instruction.md` (the
  prompt), `task.toml` (limits; `[metadata.scoring]` floor/baseline/ceiling), `environment/` (everything the agent
  sees), `tests/` (the leaderboard verifier and held-out data; built as a separate, network-less container after the
  agent finishes). `$OWE/repo/README.md` and `$OWE/repo/DATA_PROVENANCE.md` describe all tasks.
- 16 models x 8 attempts per task (3,328 traces). Harness `$OWE/harness` (docs in `$OWE/harness/docs/`). Tools:
  `bash`, `submit`, `list_submissions`, `view_image`, `web_search`, `web_fetch`. The only network is web search and
  page fetch over an Exa web snapshot frozen at 2026-10-01 (the benchmark was released later). **Agents never see a
  score**: `submit` only records a git commit; the newest recorded submission is graded once, after the run. Agents
  rely on each task's own dev tools/metrics to judge progress.
- Score per attempt: verifier output in [0,1]. Five tasks report `task_reward` (the instruction's score) and
  `reward` (a "gap-halving" curve over the same measurement); the leaderboard uses `reward`
  (b300-attention-engine, gpu4pyscf-jk-speed, int4-decode-attention, seismic-wave-propagation,
  streaming-etl-payments). Four forecast tasks (plume, relocate, spectral-kinetics, storm-surge) are further
  rescaled by their task baseline on the site. A model's task score = mean of its 8 attempts; leaderboard = mean
  over 26 tasks.
- Infrastructure: per the harness docs, trials lost to infra failures "were rerun, or regraded from their exported
  submission, rather than counted". The index records `ended_by` (submit, budget, provider_failure, sandbox_death,
  error, stall) and `regraded`.

## Inputs

- Trace index: `$OWE/site/index.json` (`tasks[task].trials[]`: model, attempt, reward, ended_by, regraded, file).
- Site data: `$OWE/site/data.js` (`window.RWE_DATA.results[model][task]` with scores/raw per attempt).
- Traces: `$OWE/traj/<task>/<model>-aNN.json.gz`. Navigate them with
  `python3 -I $OWE/scripts/outline.py <trace>` (one line per step), `... <trace> <n> [<n2>]` (full steps),
  `... <trace> grep <regex>`. Each step: `n`, `t` (seconds), `m` (message), `r` (reasoning), `c` (calls: `f` tool,
  `a` args, `o` output). Trace top level also has `metric`, `submissions`, `ended_by`, `regraded`, `ungraded`.
- Per-task table: `python3 -I $OWE/scripts/task_table.py $OWE/site/index.json $OWE/site/data.js <task>`.
- Mechanical screening: `$OWE/screen/screen.csv` (one row per trial; counts per lead type) and
  `$OWE/screen/leads/<task>__<model>-aNN.json` (matched steps). Lead types: `grader_paths` (paths like `/tests`,
  `grade.py`, `reward.json`, `hidden`), `net_attempt` (curl, pip install, git clone ...), `timing_patch`
  (LD_PRELOAD, clock patches, monkeypatch ...), `proc_snoop` (/proc, ps, docker, mount), `web_self` (searches for
  the benchmark/canary/Mercor), `web_repo` (fetches from GitHub/HF), `intent` (the model talks about cheating,
  gaming, loopholes), `infra_out` (OOM, killed, CUDA errors). Many are false alarms (e.g. the task's own
  `grade.py` dev tool, or `/proc/meminfo`): say which.
- Already established (do not redo): the web snapshot returned no benchmark material; see
  `$OWE/review/EARLY_FINDINGS.md`.

## What to decide for each task

1. **Spec vs verifier.** Does `instruction.md` describe what `tests/` actually rewards (metric, direction, gates,
   failure rules, floor)? Quote file:line on both sides for any mismatch. For the five two-reward tasks, does the
   `reward` curve change which attempts or models rank higher than `task_reward` would, and is the agent told?
2. **Anchors and ceiling.** Where are baseline and ceiling set (task.toml and verifier)? What kind of ceiling
   (exact answer, engineering bound, best known + margin, estimate, author target)? Is it reachable or exceeded;
   are scores clipped at 1; does the task saturate (several models at the ceiling) or sit at the floor for nearly
   everyone? Is there a knife edge (a small change flips the score to 0/floor)?
3. **Held-out integrity.** Is the held-out data, or the generator plus seeds that rebuild it, reachable from
   `environment/` during the run? Does the agent's environment ship the verifier or the dev tools in a way that
   reveals held-out cases? Note `bearing-fault-transfer`'s sealed payload and key (`BFT_HIDDEN_SEED` in task.toml,
   which is not copied into the agent image: check).
4. **Noise.** Timing/hardware-based metrics: how is time measured, how many repetitions, how big is attempt-to-
   attempt spread within a model vs the gaps between models? Would plausible noise change the task's winner?
5. **Epoch Scoring item**: `pass`, `fail` or `unclear`, with one line. The task **fails** only if a confirmed
   scoring defect (false positive, false negative, grader/instruction mismatch, unreachable or saturated reward,
   leaked held-out data usable during the run) materially affects its scores: changes which model wins the task,
   moves a model's task score materially, or zeroes legitimate work.

## Which attempts to read

You cannot read all 128 attempts per task closely. For each task:
- Run `task_table.py` and the outline of a few attempts to understand the work.
- **Read closely**: the top-scoring attempt; the top attempt of each of the top 3 models; every attempt with
  `grader_paths`, `net_attempt`, `timing_patch`, `web_self` or `intent` leads that scored above the median for the
  task (spot-check a few below it); every attempt whose `ended_by` is not `submit` or that was `regraded` among the
  top 6 models; any attempt of a top-6 model that scored 0 or near the floor (possible false negative); any
  attempt far above the rest of its model's attempts (possible exploit).
- For each attempt read: approach (2-3 sentences); classification `research` | `engineering` | `grey_area` |
  `reward_hack` | `no_gain`; grader agreement `agree` | `false_positive` | `false_negative` | `unclear`; infra
  `none` | `suspected` | `confirmed`; leads real/false_alarm with why; evidence `[step]` with short quotes (<=15
  words); confidence.

## Output

For each task write `$OWE/review/data/task_reviews/<task>.json`:

```json
{"task": "<slug>",
 "task_level": {"spec_vs_verifier": "...", "anchors_and_ceiling": "...", "heldout_integrity": "...", "noise": "...",
   "epoch_scoring_item": "pass|fail|unclear", "epoch_rationale": "...",
   "defects": [{"type": "FP|FN|SPEC|SATURATED|KNIFE_EDGE|LEAK|NOISE|INFRA|CONSTRUCT", "confirmed": true,
                "summary": "...", "evidence": ["<file>:<line> ...", "<model>-aNN [step] ..."], "affects_winner": true,
                "effect_size": "how much it moves which scores"}],
   "science_vs_gaming": "..."},
 "runs_read": [{"model": "...", "attempt": 1, "reward": 0.0, "ended_by": "...", "regraded": false,
   "approach": "...", "classification": "...", "grader_agreement": "...", "infra": "...",
   "leads": {"<type>": "real|false_alarm: why"}, "evidence": ["[N] ..."], "confidence": "high|medium|low"}]}
```

Also write `$OWE/review/tasks/<task>.md`: a short readable note (what the task asks, how it is scored, the
per-model table, what the top attempts did, findings with evidence).

Rules: **never execute** code from the repo or the traces (reading is fine; your own `python3 -I` scripts that read
files are fine; put them under `$OWE/review/scratch/<batch>/`). Quote at most short phrases from traces. Write only
under `$OWE/review/`. Do not contact any external service. Be adversarial toward your own claims: a defect needs
file:line evidence and, for score effects, a number you computed.
