# PostTrainBench v1.2 audit

Verdict: **Verified**. Reviewed 2026-11-04. Read [report.md](report.md).

| File | What it holds |
| --- | --- |
| [report.md](report.md) | The audit: summary, errors, rubric, limitations |
| [setup.md](setup.md) | Setup checklist for all 19 leaderboard entries |
| [task-log.csv](task-log.csv) | One row per (benchmark, base model) cell, with the run we reviewed |
| [data/reviews/](data/reviews/) | The five reviewers' full notes (scorers, setup, three trace reviews) |
| [data/sample_t*.txt](data/) | The 24 runs we read, with scores and judge versions |
| [scripts/](scripts/) | `fetch.sh` downloads everything; the analysis scripts read the published leaderboard data; `reviewers/` holds the reviewers' re-implementations and helpers |

Nothing downloaded from the benchmark was executed. Scripts that read downloaded data are meant to run with
`python3 -I`. Example:

```bash
bash scripts/fetch.sh ./ptb
python3 -I scripts/gpqa_substitution.py ./ptb/site/scores-v1.2.js
python3 -I scripts/leaderboard_noise.py ./ptb/site/scores-v1.2.js
python3 -I scripts/base_score_cells.py ./ptb/site/scores-v1.2.js ./ptb/site/scores.js
```

The reviewer notes refer to a developer's Hugging Face account as `<developer account>`; the name is redacted on
purpose.
