# Open Benchmark Review: audits

The evidence behind the reviews at [openbenchmarkreview.org](https://openbenchmarkreview.org): reports, task logs,
review protocols, and the scripts that reproduce every count.

Reviews apply [Epoch AI's benchmark review rubric](https://epoch.ai/data/benchmark-reviews-documentation/methodology)
(Rubric v1) as written. A benchmark is Flawed when errors affect at least 20% of its score. Details are in
[methodology/rubric.md](methodology/rubric.md).

## RSI Benchmarks

| Benchmark | Verdict | Affected | Reviewed | Report |
| --- | --- | --- | --- | --- |
| PreTrainBench | **Verified** | 0 of 1 task | 2026-12-14 | [audits/pretrainbench](audits/pretrainbench/README.md) |
| FrontierRSI (Abundant) | **Verified** (v1.1; v1.01 Flawed) | 0 of 27 tasks | 2026-12-04 | [audits/frontierrsi](audits/frontierrsi/report.md) |
| PostTrainBench (aisa-group) | **Verified** | 0 of 24 tasks | 2026-11-04 | [audits/posttrainbench](audits/posttrainbench/report.md) |
| AutoResearchExam (Bespoke Labs) | **Verified** | 4 of 29 tasks | 2026-11-11 | [audits/autoresearchexam](audits/autoresearchexam/report.md) |
| HackBench (Meta) | **Flawed** | 107 of 169 records | 2026-11-03 | [audits/hackbench](audits/hackbench/report.md) |
| FrontierCS 2 | **Flawed** | 15 of 48 tasks | 2026-11-03 | [audits/frontiercs-2](audits/frontiercs-2/report.md) |
| DeepRSI (Hillclimb) | **Flawed** | 5 of 15 tasks | 2026-11-03 | [audits/deeprsi](audits/deeprsi/report.md) |
| FrontierML (Induction Labs) | **Flawed** | 7 of 21 tasks | 2026-11-03 | [audits/frontierml](audits/frontierml/report.md) |
| AI4AI-Bench (Einsia) | **Flawed** | 4 of 10 tasks | 2026-11-03 | [audits/ai4ai-bench](audits/ai4ai-bench/report.md) |

## Engineering Benchmarks

| Benchmark | Verdict | Affected | Reviewed | Report |
| --- | --- | --- | --- | --- |
| OpenWorldEngineer (Mercor) | **Verified** | 1 of 26 tasks | 2026-11-18 | [audits/openworldengineer](audits/openworldengineer/report.md) |

Each report pins the exact version it reviewed.

## What's in an audit folder

- `report.md`: the review
- `task-log.csv`: one row per task, with its classification and evidence
- `scripts/`: fetch the public data and reproduce the counts
- `data/` and other folders: per-task evidence

Some datasets are gated or can't be rehosted. Those audits publish derived results and short quotes only, and their
scripts rebuild the rest from the original source.

New audits start from [templates/](templates/).

## Corrections

Open an issue with the review, the finding and your evidence, or email `reviews@openbenchmarkreview.org`.
Benchmark developers can ask for their response to be linked from the review.
