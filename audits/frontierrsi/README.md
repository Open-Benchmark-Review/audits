# FrontierRSI audit

Verdict: **Verified** for v1.1 (0 of 27 tasks; a reward hack we found was fixed after review); v1.01 was **Flawed** (6 of 27). Reviewed 2026-12-04.
Read [report.md](report.md).

| File | What it holds |
| --- | --- |
| [report.md](report.md) | The audit: summary, method, the counted errors, issues not counted, leaderboard, rubric |
| [task-log.csv](task-log.csv) | One row per task: area, whether its grader is public, winner, first, second and third pass, final decision, and the winner and effect on the updated leaderboard |
| [protocol/](protocol/) | The review protocol and the second-pass brief |
| [data/task_reviews/](data/task_reviews/) | Per-task reviews (JSON): task-level findings and calls on the closely read trials |
| [data/task_notes/](data/task_notes/) | The same reviews as readable notes |
| [data/second_pass/](data/second_pass/) | The adversarial second pass on the 14 tasks the first pass did not clear |
| [data/third_pass/](data/third_pass/) | The third check on the four counted findings with the most room for doubt |
| [data/screening/](data/screening/) | Mechanical screening of every published trajectory (`screen.csv`) and the flagged steps (`leads/`) |
| [data/v1.1/](data/v1.1/) | The v1.1 review: per-task notes on the 8 rebuilt tasks (`review/`), screening of the 530 new trials with a verdict on every lead (`screening/lead_verdicts.json`) and of the 108 MiniMax M4 trials added later (`screening_minimax/`), leaderboard analysis and trajectory fingerprints; scripts in [scripts/v1.1/](scripts/v1.1/) |
| [data/screening_update/](data/screening_update/) | Screening of the 918 trials added on 2026-11-22 and of the 36 launch trials whose trajectories became public then, with a verdict on every lead (`lead_verdicts.json`, `launch_newly_public/verdicts.md`) |
| [data/leaderboard.txt](data/leaderboard.txt) | Score reproduction, intervals and window sensitivity on the updated leaderboard ([launch version](data/leaderboard_launch.txt)) |
| [data/recheck_effects.txt](data/recheck_effects.txt) | Each counted finding's effect recomputed on the updated scores |
| [data/traj_sha256.txt](data/traj_sha256.txt), [data/site_sha256.txt](data/site_sha256.txt) | Fingerprints of every trajectory (2026-11-28; [launch fetch](data/traj_sha256_launch.txt)) and of the site data we reviewed |
| [scripts/](scripts/) | Download, screening, trajectory navigation, leaderboard and re-check scripts; `first_pass/`, `second_pass/`, `third_pass/` and `screening_update/` hold the reviewers' own scripts; `trial_id_map.txt` maps the 2026-11-21 trial ids in `data/` to today's |

Nothing downloaded from the benchmark was executed. Scripts that read downloaded data are meant to run with
`python3 -I`. The trajectories themselves are not republished; [scripts/fetch_traj.sh](scripts/fetch_traj.sh) fetches
them from the public experiment, and [data/traj_sha256.txt](data/traj_sha256.txt) checks them.
