# AutoResearchExam audit

Verdict: **Verified**. Reviewed 2026-11-11. Read [report.md](report.md).

| File | What it holds |
| --- | --- |
| [report.md](report.md) | The audit: summary, method, errors, issues not counted, leaderboard, rubric, limitations |
| [setup.md](setup.md) | Evaluation setup checklist |
| [task-log.csv](task-log.csv) | One row per task: winner, first and second pass, final decision, notes |
| [protocol/](protocol/) | The review protocol and the second-pass brief |
| [data/task_reviews/](data/task_reviews/) | Per-task reviews (JSON): task-level findings and a call on every run |
| [data/task_notes/](data/task_notes/) | The same reviews as short readable notes |
| [data/second_pass/](data/second_pass/) | The adversarial second pass on the 11 tasks the first pass did not clear |
| [data/screen_runs.csv](data/screen_runs.csv), [data/leads/](data/leads/) | Mechanical screening of all 353 runs and the flagged snippets |
| [data/runs.csv](data/runs.csv), [data/rollouts_sha256.txt](data/rollouts_sha256.txt) | Every run we reviewed, with its published metrics and the SHA-256 of its file |
| [data/leaderboard.txt](data/leaderboard.txt) | Leaderboard recomputation, bootstrap and intervals |
| [scripts/](scripts/) | Download, screening, workspace, leaderboard and task-log scripts; `first_pass/` and `second_pass/` hold the reviewers' own scripts |

Nothing downloaded from the benchmark was executed. Scripts that read downloaded data are meant to run with
`python3 -I`. The trajectories are not copied here; download them from the benchmark site:

```bash
mkdir -p are-data && while read -r p; do bash scripts/fetch_one.sh "$p" are-data; done < scripts/rollout_paths.txt
curl -sSL -o are-data/rollout_index.json https://benchmarks.bespokelabs.ai/autoresearchexam/public-rollout-data/index.json
(cd are-data && sha256sum -c ../data/rollouts_sha256.txt)
python3 -I scripts/screen.py are-data out
```

`leaderboard.py` and `build_workspace.py` also read the site's `site-data.js`
(`https://benchmarks.bespokelabs.ai/autoresearchexam/site-data.js`):

```bash
python3 -I scripts/leaderboard.py are-data/rollout_index.json site-data.js
python3 -I scripts/task_log.py . are-data/rollout_index.json
```

The scripts in `first_pass/` and `second_pass/` were written during the review against a working layout that is not
published (per-task folders under `ws/`); `build_workspace.py` rebuilds it. They are included as a record of how each
number was derived.
