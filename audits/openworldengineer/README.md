# OpenWorldEngineer audit

Verdict: **Verified**. Reviewed 2026-11-18. Read [report.md](report.md).

| File | What it holds |
| --- | --- |
| [report.md](report.md) | The audit: summary, method, the counted error, issues not counted, leaderboard, rubric, behaviour notes |
| [setup.md](setup.md) | Evaluation setup checklist |
| [task-log.csv](task-log.csv) | One row per task: winner, first and second pass, final decision, issues |
| [protocol/](protocol/) | The review protocol and the second-pass brief |
| [data/task_reviews/](data/task_reviews/) | Per-task reviews (JSON): task-level findings and calls on 189 closely read attempts |
| [data/task_notes/](data/task_notes/) | The same reviews as readable notes |
| [data/second_pass/](data/second_pass/) | The adversarial second pass on the 6 tasks the first pass did not clear |
| [data/screening/](data/screening/) | Mechanical screening of all 3,328 attempts (`screen.csv`) and the flagged steps (`leads/`) |
| [data/traces_sha256.txt](data/traces_sha256.txt), [data/index_sha256.txt](data/index_sha256.txt) | Fingerprints of every trace and of the trajectory index we reviewed |
| [data/runtime_files_sha256.txt](data/runtime_files_sha256.txt) | Fingerprints of the run-time task files Mercor sent us (not republished) |
| [scripts/](scripts/) | Download, screening, trace navigation, per-task tables, leaderboard and task-log scripts; `first_pass/` and `second_pass/` hold the reviewers' own scripts |

Nothing downloaded from the benchmark was executed. Scripts that read downloaded data are meant to run with
`python3 -I`. The traces are not copied here; download them from the leaderboard site:

```bash
mkdir -p owe/traj owe/site
curl -sSL -o owe/site/index.json https://openworldengineer.mercor.com/traj/index.json
curl -sSL -o owe/site/data.js https://openworldengineer.mercor.com/assets/data.js
while read -r p; do bash scripts/fetch_one.sh "$p" owe/traj; done < scripts/trace_paths.txt
(cd owe/traj && sha256sum -c ../../data/traces_sha256.txt)
python3 -I scripts/screen.py owe/site/index.json owe/traj out
python3 -I scripts/leaderboard.py owe/site/data.js
python3 -I scripts/task_log.py . owe/site/data.js
```

`scripts/outline.py <trace>` prints one line per step; `scripts/outline.py <trace> <n>` prints a step in full.
The reviewers' scripts in `first_pass/` and `second_pass/` were written against our working layout (`<OWE>` in the
protocol); they are included as a record of how each number was derived. The leaderboard site's files may have
changed since 2026-11-18; the fingerprints identify the versions we reviewed.
