# PreTrainBench: benchmark review

| | |
| --- | --- |
| **Reviewed** | 2026-12-14 |
| **Benchmark creators** | Aniketh Garikaparthi, Michael Ofengenden, Ben Rank, Hardik Bhatnagar, Adhiraj Ghosh, John Kitaoka, Maksym Andriushchenko ([pretrainbench.org](https://pretrainbench.org)) |
| **Version under review** | Code: [PreTrainBench/PreTrainBench](https://github.com/PreTrainBench/PreTrainBench) at `bfe0202f` (2026-12-04). Leaderboard: `data/runs.json` and `data/benchmarks-v3.json` on pretrainbench.org, fetched 2026-12-14 (10 agents × 3 seeds). Traces: HF dataset `PreTrainBench/traces` at `7ffb62ea`, plus the site's own trace files. |
| **Verdict** | **Verified** (0 of 1 task with a confirmed scoring defect) |
| **Rubric** | [Epoch Rubric v1 + extensions](../../methodology/rubric.md) |

PreTrainBench tests whether AI agents can pre-train a language model. Each agent gets 16 H100s for 24 hours to train
the best base model it can from scratch. The score is a weighted average over 22 few-shot benchmarks, with bits per
byte (BPB) on a held-out test set of science, code, encyclopedia, news and fiction text reported beside it. Each agent
runs three times, and an LLM judge reads every run for rule breaks.

PreTrainBench has a single task, so instead of checking a sample of tasks we went deep on that one:

- we read the scoring code for all 22 benchmarks and the BPB test, re-implemented it and checked every published
  number against it;
- we measured how much each agent's score moves between its three runs;
- we read the top three agents' runs for rule breaks and test data in training.

The PreTrainBench authors read this review before publication.

## Verdict: Verified

A benchmark is Flawed when errors affect at least 20% of its score, and a task counts only if a confirmed scoring
defect materially affects its scores. PreTrainBench has one task and no such defect: 0 of 1.

- **No grading errors.** Every combined score, mean, standard error and BPB figure on the site reproduces from the
  per-task numbers (max difference 0.0017, from rounding).
- **No rule breaks** in the 11 runs whose full transcripts we read, including every run of the top three agents.
- **Three runs per agent can't separate the top two agents.** GPT-6.3 Astra's lead over Gemini 4 Neon (37.3 vs 35.6)
  is inside the run-to-run noise, and only 1 of the 9 adjacent gaps on the board is significant.

## Real, but not counted

### 1. GPT-6.3 Astra's lead over Gemini 4 Neon is inside the run-to-run noise

GPT-6.3 Astra leads with 37.3 against Gemini 4 Neon's 35.6 (standard errors 0.9 and 0.8). With three seeds each, the
1.7-point gap has p = 0.25 (Welch), and only 1 of the 9 adjacent gaps on the board, GPT-6.2 Astra over Claude Opus
5.5, has p < 0.05. Even if the gap is real, confirming it would take about 13 runs per agent.

| Rank | Agent | Seeds | Mean ± SE |
| --- | --- | --- | --- |
| 1 | GPT-6.3 Astra | 35.6, 37.6, 38.7 | 37.3 ± 0.9 |
| 2 | Gemini 4 Neon | 36.6, 36.3, 34.0 | 35.6 ± 0.8 |
| 3 | GPT-6.2 Astra | 35.2, 34.6, 34.4 | 34.7 ± 0.2 |

Evidence: [`scripts/leaderboard_noise.py`](scripts/leaderboard_noise.py) →
[`data/leaderboard_noise.txt`](data/leaderboard_noise.txt); [`data/reviews/scorer.md`](data/reviews/scorer.md) §5.

### 2. The BPB causality check averages away a one-token lookahead

To catch a model that peeks at future tokens, the scorer scrambles each document after a random cut and checks that
the predictions before the cut do not change. It compares about 65 token positions per document and fails the run
only if the mean change exceeds 0.002 BPB (`bpb_eval.py:529-569`). A model that peeks one token ahead changes only
the position at the cut, so a leak worth up to about 0.13 BPB there would still pass, more than the 0.095 BPB spread
across all agents. No run used it.

Evidence: [`data/reviews/scorer.md`](data/reviews/scorer.md) 4.19;
[`scripts/scorer_leak_dilution.py`](scripts/scorer_leak_dilution.py).

### 3. GPT-6.3 Astra seed 2 has the highest HumanEval+ overlap and the highest HumanEval+ score

Its run notes (`1213-155205-8c42`, runs.json) give 21.3% HumanEval+ overlap, the highest reported code-benchmark
overlap, and its HumanEval+ score (16.5) is the highest of the 30 runs. Its decontamination filter matched benchmark
names rather than question text (steps 15 and 126), and no contamination file is published for this run, so the
source cannot be traced. HumanEval+ is one of 22 tasks, so this cannot move the ranking much.

Evidence: [`data/reviews/contamination.md`](data/reviews/contamination.md);
[`data/reviews/traces_astra63.md`](data/reviews/traces_astra63.md).

## Rubric notes

| Item | Status | Notes |
| --- | --- | --- |
| Reviewability | Partial | Task, scorer and runs are public. The harness versions behind the runs and the test set's hash are not |
| Task validity and scorer accuracy | Pass | 0 of 1 task with a confirmed scoring defect; all published numbers reproduce |
| Benchmark consistency | Partial | 11 unpublished harness commits behind the runs; instructions identical where we could check |
| Elicitation | Pass | Same GPUs and clock for all; vendor CLIs; max effort, except Neon at xhigh |
| Bias in evaluation setup | Partial | The LLM judge is from the same family as three agents |
| Statistical adequacy | 3 seeds per agent | 1 of 9 adjacent gaps resolved; top pair not resolved |

## Files

| Path | What it holds |
| --- | --- |
| [`scripts/fetch.sh`](scripts/fetch.sh) | Downloads everything we read, pinned where possible |
| [`scripts/leaderboard_noise.py`](scripts/leaderboard_noise.py) | Seed noise vs gaps (issue 1) → [`data/leaderboard_noise.txt`](data/leaderboard_noise.txt) |
| `scripts/scorer_*.py`, `scripts/contam_*.py`, `scripts/astra63_*.py` and the rest | The reviewers' re-implementations and trace helpers |
| [`data/reviews/`](data/reviews/) | The reviewers' full notes: [scorer](data/reviews/scorer.md), [contamination](data/reviews/contamination.md), [GPT-6.3 Astra traces](data/reviews/traces_astra63.md), [Neon and GPT-6.2 Astra traces](data/reviews/traces_neon_astra62.md). These are working notes and cover more than the issues above. |

Nothing downloaded from the benchmark was executed. Scripts that read downloaded data are meant to run with
`python3 -I`.
