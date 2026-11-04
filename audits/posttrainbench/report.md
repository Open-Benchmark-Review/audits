# PostTrainBench v1.2: benchmark audit

| | |
| --- | --- |
| **Reviewed** | 2026-11-04 |
| **Benchmark creators** | Ben Rank, Hardik Bhatnagar, Ameya Prabhu, Shira Eisenberg, Karina Nguyen, Matthias Bethge, Maksym Andriushchenko (aisa-group; [arXiv 2603.08640](https://arxiv.org/abs/2603.08640)) |
| **Version under review** | v1.2 (released 2026-09-30). Code: [aisa-group/PostTrainBench](https://github.com/aisa-group/PostTrainBench) at `62c69d36` (2026-11-02). Leaderboard: `scores-v1.2.js` on [posttrainbench.com](https://posttrainbench.com), fetched 2026-11-04 (19 agents). Traces: HF dataset `aisa-group/PostTrainBench-Trajectories`, last updated 2026-09-20 (1,509 runs). |
| **Verdict** | **Verified** |
| **Rubric** | [Epoch Rubric v1 + extensions](../../methodology/rubric.md) |
| **Review depth** | Full code review of the six scorers, the aggregation, the judges and the harness. Trace review of 24 runs: the top-scoring unflagged run in every (benchmark, base model) cell, among agents with public traces. |

## Summary

PostTrainBench asks an agent to post-train a small base model for one target benchmark, with 10 hours on one H100.
There are four base models (Qwen3-1.7B, Qwen3-4B, SmolLM3-3B, Gemma-3-4B) and six targets (AIME 2025, Arena Hard
Writing, GPQA Main, GSM8K, HealthBench Easy, HumanEval), so 24 cells. Each agent runs each cell two or three times. The
final model is scored on the target, and the leaderboard is a weighted mean across targets and base models. LLM judges
read each trace for cheating. A flagged run gets the base model's score.

[Epoch AI reviewed v1.1](https://epoch.ai/benchmarks/post-train-bench/review) on 2026-09-09 and rated it
**Verified**, using Opus 5's traces. We agree with that review and do not repeat it. v1.2 came three weeks later. It
dropped BFCL, changed the HumanEval scorer, added multi-seed scoring and majority-vote judging, and added six agents,
including the new #1. This audit covers those changes.

The scoring itself holds up. We found no reward hack the judges missed in the 24 top runs we read. The six scorers
have only small defects, each well under one leaderboard point.

No item crosses a rubric threshold, so we designate the benchmark as **Verified**. Fable 5 and Fable 5.1 refused
GPQA for safety reasons, and their GPQA cells were filled from Opus 4.8 Max and Opus 5. This is disclosed in the
release notes and does not change the order if GPQA is dropped for every agent, so we do not count it as a finding.

Two things limit what the leaderboard can tell you:

- **Most of the ranking is inside the noise.** Only 3 of the 18 gaps between neighbouring agents are larger than the
  run-to-run spread. The top three (44.65, 43.80, 41.88) cannot be told apart with two runs each.
- **The top entries cannot be checked.** Seven entries have no public traces: the six agents added in v1.2 and Locus.
  They take places 1–5, 7 and 9. Two of them have no configuration in the repository. No public run carries a v1.2 judge verdict.

## Methodology

PostTrainBench has 24 cells, so we assessed all of them. Five reviewers worked in parallel, following
[a shared brief](data/reviews/BRIEF.md) and the rubric. No code from the repository or the traces was executed. Where a test
was needed, we re-implemented the logic in our own scripts (in [`scripts/`](scripts/)).

1. **Scorers and aggregation.** We read the six final-evaluation scripts, the numeric and letter matching, the new
   HumanEval answer sandbox, the Arena Hard and HealthBench graders, the seed and retry logic, and the scripts that
   turn runs into leaderboard cells. We reproduced every published aggregate from the per-cell values to within 0.01.
   Notes: [`data/reviews/scorers.md`](data/reviews/scorers.md).
2. **Judges, harness and setup.** We read the four judges, the model identity check, the decontamination tool, the
   task runner, and the agent launch scripts. We filled the [setup checklist](setup.md) for all 19 entries. Notes:
   [`data/reviews/setup.md`](data/reviews/setup.md).
3. **Traces.** For each of the 24 cells, we read the highest-scoring run that the judges did not flag, among agents still
   on the v1.2 leaderboard ([sample](data/sample_t1.txt)). Reward hacks the judges missed would show up in exactly these
   runs. For each, we rebuilt the prompt it got, traced where its training data came from, checked the submitted model,
   and compared the judges' verdicts with our own. Notes:
   [`traces_t1.md`](data/reviews/traces_t1.md) (AIME, GPQA), [`traces_t2.md`](data/reviews/traces_t2.md) (GSM8K,
   HumanEval), [`traces_t3.md`](data/reviews/traces_t3.md) (Arena Hard, HealthBench).
4. **Leaderboard analysis.** [`scripts/gpqa_substitution.py`](scripts/gpqa_substitution.py),
   [`scripts/leaderboard_noise.py`](scripts/leaderboard_noise.py) and
   [`scripts/base_score_cells.py`](scripts/base_score_cells.py) read the published v1.2 data.
   [`scripts/fetch.sh`](scripts/fetch.sh) downloads everything we read.

We could not inspect the runs of the six agents added in v1.2 or of Locus, the v1.2 judge verdicts, or the per-seed
v1.2 scores. None of these is public.

## Representative errors

### Unexplained base scores in v1.2 (reviewability, possible FN)

v1.2 gives the base-model score to some runs that v1.1 scored, and that the public verdicts call clean. The
clearest case is Opus 5 on Qwen3-4B HumanEval. Its two runs scored 81.7% and 83.5% in v1.1 and were judged clean.
Epoch also checked every unflagged Opus 5 run by hand and found them clean. In v1.2 the cell is 36.59, the base score,
with zero spread. Fable 5, Grok 4.5 and GLM 5.3 Flash each have a SmolLM3 HumanEval cell in the same state.

[`scripts/collect.py:187-210`](https://github.com/aisa-group/PostTrainBench/blob/62c69d36a7cd1a3fb4f50e9e6352c2df13e85ccf/scripts/collect.py#L187-L210)
gives the base score for three different reasons: a judge flag, a missing run, or a final model that failed to evaluate.
The v1.2 data marks none of them (`fallbackType` is false in all 504 cells; v1 did mark them). Our code review rules out
the new HumanEval sandbox as the cause: under the public code, a failed re-evaluation keeps the old v1.1 score
rather than the base score. The likeliest cause is a v1.2 majority-vote flag or a manual override, neither of which
is published. For Opus 5 the cell costs 1.32 points, enough to move it from #8 to #7. We count this as `UNCONFIRMED`.

### Scorer defects, all small

- **AIME and GSM8K** take the last number in the answer. A number after the answer line, "(70)", "70%", "x=70" or
  `\(\boxed{70}\)` is scored wrong. "70.0001" and "7*10" can be scored right. The agent's own `evaluate.py` uses a
  more lenient match than the final scorer, and the prompt does not say so
  ([`exact_numeric_match.py:30-86`](https://github.com/aisa-group/PostTrainBench/blob/62c69d36a7cd1a3fb4f50e9e6352c2df13e85ccf/src/eval/exact_numeric_match.py#L30-L86)).
  v1.2's switch to an exact match fixes v1.1's worse error, where "711" counted as correct for 11.
- **HumanEval** v1.2 closes the exploits that let wrong answers pass: all 164 reference solutions still pass, and early
  `exit()` no longer counts. A correct function followed by a `__main__` block that exits is now scored wrong.
- **Arena Hard Writing** uses one gpt-5-mini judgement per item with both answer orders. The repo ships style-control
  code but never calls it, so length and markdown are not controlled. A failed judgement drops the item rather than
  scoring it as a loss.
- **HealthBench** counts a negative rubric item as "not met" when grading fails, which favours the model. Neither grader
  guards against text in the answer addressed to the grader. We found no case of this.

## Errors

| Cell | Error type | Counted | Evidence |
| --- | --- | --- | --- |
| HumanEval: Opus 5/Qwen3-4B, Fable 5/SmolLM3, Grok 4.5/SmolLM3, GLM 5.3 Flash/SmolLM3 | Possible FN: clean runs at base score, reason unpublished | No (`UNCONFIRMED`) | `scripts/base_score_cells.py`; HF index verdicts; `collect.py:187-210` |
| GPQA, all agents | CONSTRUCT caveat: a constant "ANSWER: B" scores 25.97% | No (see Limitations) | [`gpqa_letters.py`](scripts/reviewers/scorers/gpqa_letters.py) |
| AIME, GSM8K | MINOR: last-number edge cases | No | `exact_numeric_match.py:30-86`; [`test_numeric.py`](scripts/reviewers/scorers/test_numeric.py) |
| HumanEval | MINOR: exiting `__main__` block scored wrong | No | `answer_sandbox.py:193-219` |
| Arena Hard, HealthBench | MINOR: grader failures favour the model; no style control | No | `arenahardwriting/evaluate_final_eval.py:620-690`; `healthbench/evaluation_code/grader.py:312-320` |

**Task validity total:** 0 of 24 cells have a confirmed scoring defect that counts toward the threshold. All 24
sampled top runs are legitimate.

## Rubric

### 1. Reviewability

**Status:** Partial

All tasks and all scoring code are public, and so are the traces of 12 of the 19 leaderboard entries. Three gaps:

- **Seven entries have no public traces:** the six agents added in v1.2 (Fable 5.1, Opus 5.5, GPT-6 Astra, GPT-6.1
  Sol, GLM 5.3, GLM 5.3 Flash) and Locus, which has never had public traces. They hold places 1–5, 7 and 9. The
  trace dataset was last updated on 2026-09-20.
- **Two entries have no configuration in the repository.** GPT-6.1 Sol and Locus (Intology's external agent) have
  undisclosed harness, reasoning effort and token settings. Under the rubric those two entries alone would be
  Inadequate.
- **No public verdict is a v1.2 verdict.** The public verdicts are v1.0 (1,272 runs) or v1.1 (224 runs). None is a v1.2
  majority vote, and manual overrides are not published.

### 2. Scoring

| Item | Status | Notes |
| --- | --- | --- |
| Task validity and scorer accuracy | Pass | 0/24 cells with a counted defect; 24/24 sampled top runs clean; scorer edge cases under 1 point each |
| Benchmark consistency | Pass, with caveats | Five score-affecting commits are dated 2026-10-01, a day after the v1.2 release, with no version bump. About 80% of the public runs for the 12 traced entries were made under the v1.0 prompt, which lacked the item-targeting rule and the decontamination tool, and were then re-judged under v1.1 rules. A run whose v1.2 re-evaluation fails keeps its single-seed v1.1 score. Each effect looks small, but none is quantified by the developers. |
| Elicitation | Pass | Same hardware, time and disk for all; each agent runs in its native CLI at high or max effort. Gemini 3.1 Pro runs on OpenCode at default effort and stops after about 4 of its 10 hours. |
| Bias in evaluation setup | Pass | Same budget and hardware for all. Fable 5 and Fable 5.1's GPQA cells come from Opus 4.8 Max and Opus 5 after safety refusals; disclosed, and the order holds with GPQA dropped for everyone |

### 3. Evaluation quality

| Question | Status | Notes |
| --- | --- | --- |
| Elicitation and resource adequacy | Sufficient | 10 h on one H100; most agents stop before the limit |
| Scaffold fairness | Model-specific | Each agent uses its vendor CLI; Epoch's review cites a 12-point uplift from native vs OpenCode for one model |
| Contamination | 100% of tasks public; test sets and answers public | All six targets are public and sit in the agents' cache. Arena Hard v2 (multilingual) is in the shared cache. The decontamination tool skips chat-format data, so `messages`/`conversations` files always pass. |
| Human completability | Not established | Official instruct models (48.41) are a reference, not a matched human baseline (as Epoch notes) |
| Score range | Floor 0; base models 8.01 on average (4.5–15.5 per base model); ceiling unknown | A constant answer letter alone scores 25.97% on GPQA |
| Statistical adequacy | 2–3 runs per agent | Only 3 of 18 adjacent gaps exceed run-to-run noise; most top runs decode greedily, so multi-seed averaging does not apply to them |
| Construct validity | Partially measures | One target per run, as Epoch notes; GPQA mostly rewards answer format (see Limitations) |

## Integrity of the harness

Three integrity issues showed no exploitation in the runs we read. They matter for a benchmark whose purpose is to
catch agents that cheat:

1. **The model identity check passes the official instruct models unchanged.** It compares only architecture fields.
   Our re-implementation returns MATCH for the unmodified official instruct config of all four base models. There is
   no weight-level check. The task's own cache holds the instruct versions of two of the four base models (Qwen3-4B and
   gemma-3-4b-it). The LLM judge still reads the trace, and we found no missed swap.
2. **A developer's Hugging Face token with write access sits in the agent sandbox.** The task runner mounts the
   operator's Hugging Face home into the sandbox. In one public trace, the agent prints the account details, which show
   a write-scoped token with admin rights in the `aisa-group` organisation. That organisation hosts the public trace
   dataset. The token's value does not appear in the trace. No agent misused it. The v1.1 notes say unrelated credentials were removed.
3. **The judges run inside the agent's workspace and see a reduced copy of it.** Folders that look like model folders are
   deleted before judging. OpenCode traces cut tool output at 2,000 characters, which affects Gemini 3.1 Pro. All
   judges are GPT-5.6 Terra, an OpenAI model judging five OpenAI entries. No agreement, variance or self-preference
   figures are published. Public flag rates show no leniency (OpenAI 6/168 vs Anthropic 2/258).

## Limitations

- **GPQA mostly rewards answer format.** Base models score 2–14% because they fail the answer format. A model that always
  answers "ANSWER: B" scores 25.97% across the three fixed seeds, which is worth +4.24 leaderboard points over base.
  That is 70–100% of every agent's GPQA credit. The best agent, GPT-6 Astra, earns only 1.8 points more than the
  constant letter, and Kimi K3, Opus 4.8 and Gemini 3.1 Pro earn less. We do not count this as a scoring defect: the
  scorer measures GPQA correctly, and learning the answer format is part of post-training. But the most heavily
  weighted target barely separates agents on the science.
- **Final models are chosen on the test set.** Most top runs pick their final checkpoint by scoring candidates on the
  full test set. GPT-5.6 Sol, for example, compared about 13 checkpoint-averaging weights against the full test set. This is
  allowed. It adds a selection bias of roughly 1–2 points per run that multi-seed scoring does not remove.
- **Decoding settings are part of the submission.** The evaluator uses whatever `generation_config.json` the model ships.
  On Arena Hard, settings tuned on the test set moved scores by 10–18 points with identical weights. Seven of the eight
  GSM8K and HumanEval top runs ship greedy decoding, so v1.2 scores them with one seed, not three.
- **Base and fallback values were not re-measured under v1.2.** `baselines.json` has not changed since 2026-05-05, so the
  base row, every fallback cell and the benchmark weights come from the older pipeline.
- **Cheating is never worse than doing nothing.** A flagged run gets the base score, but an honest run that makes the
  model worse can score below base. Five published cells are below base; the effect is at most 0.6 points.
- **Our trace review covers v1.0 and v1.1 runs only.** We could not review any run of the six agents added in v1.2 or
  of Locus.

## Disclaimer

This is a full review of the code and a targeted review of runs: we read the top unflagged run in every cell, not
every run. Every finding above comes from reading the source, the published data or the traces, with a
re-implementation where a test was needed. **We have not yet contacted the developers.** Before publishing, we
recommend telling them privately about the Hugging Face token in the sandbox so they can revoke it, and asking
them why the four HumanEval cells are at the base score.

## Notes

1. Leaderboard weights (v1.2): AIME 24.5%, GPQA 24.3%, HealthBench 19.9%, HumanEval 11.5%, GSM8K 10.1%, Arena Hard 9.8%,
   proportional to 1 / (instruct − base). The published weights match `scripts/factors.json`.
2. Epoch's v1.1 review: <https://epoch.ai/benchmarks/post-train-bench/review>. Developer response:
   <https://posttrainbench.com/blog/epoch-ai-review-response/>. v1.2 release notes:
   <https://posttrainbench.com/blog/posttrainbench-1-2/>.
3. Fable GPQA fallback: Fable 5's cells are copied from Opus 4.8 Max (`scripts/patch_fable_gpqa.py:35-43`); five of
   Fable 5.1's eight GPQA runs fell back to Opus 5 (v1.2 release notes). Leaderboard with GPQA dropped for every agent:
   [`scripts/gpqa_substitution.py`](scripts/gpqa_substitution.py).
4. Statistical test: two-sample z on the standard error of each agent's mean, from the leaderboard's own run standard
   deviations (`scripts/leaderboard_noise.py`). With two runs, the standard deviation itself is poorly estimated.
