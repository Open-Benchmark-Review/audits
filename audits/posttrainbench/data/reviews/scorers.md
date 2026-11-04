# PostTrainBench v1.2: scoring pipeline review (scorers, cascade, aggregation)

Scope: repo `aisa-group/PostTrainBench` at `62c69d36` (2026-11-02). Leaderboard data `dl/site/scores-v1.2.js`.
Paths are `path:line` from the repo root. No repo or trace code was run. I re-implemented the logic I tested in
`work/scorers/` and ran it with `python3 -I`:

- `numeric_match.py`, `test_numeric.py`: the AIME/GSM8K scorers, both the final one and the one agents see. The helpers are copied from the inspect_ai fork `rank-and-file/inspect_ai_vllm_stdout@64db0af` and `inspect_evals@06001a8`, downloaded to `dl/upstream/`.
- `gpqa_parse.py`, `gpqa_letters.py`: inspect_ai's multiple-choice answer parser, and its seeded choice shuffle for the 3 final seeds.
- `he_sim.py`, `he_driver.py`: the v1.2 HumanEval answer-sandbox protocol, run on all 164 canonical solutions. The HumanEval dataset was fetched as data to `dl/datasets/`.
- `agg_check.py`: recomputes the weights and the aggregates from `scores-v1.2.js`, and finds cells below the base score.

Epoch's v1.1 review did not cover any of S1–S16, apart from the general point that "a flagged run gets the base score".

## Findings table

| id | class | confirmed | affects | est. score impact | evidence |
|---|---|---|---|---|---|
| S1 | CONSTRUCT | yes | GPQA Main, all agents (24.3% weight) | A model that always answers "ANSWER: B" scores 25.97% and earns +4.24 leaderboard pts over base. That is 70–100% of every agent's GPQA credit. The best agent earns only +1.8 pts more. | `work/scorers/gpqa_letters.py`; `scores-v1.2.js`; `scripts/baselines.json` |
| S2 | BIAS / CONSISTENCY | yes (mechanism partly undisclosed) | Fable 5.1 and Fable 5, GPQA (all 4 cells each) | Fable 5.1 is #1 at 44.65. If its 5 fallback run-cells took the base score like every other agent's missing or failed cells: ~41.5, which would rank #4. Fable 5: 37.27 → 32.4 if all GPQA cells were at base. | `scripts/patch_fable_gpqa.py:35-43,95-100`; `dl/site/script.js:42,48`; numbers below |
| S3 | REVIEWABILITY | yes | 17 v1.2 cells exactly at base with std 0, incl. 4 HumanEval cells | Readers cannot tell a flag from a failed eval or a missing run | `scores-v1.2.js` (all 504 `fallbackType: false`) vs `scores-v1.js` (34 error, 91 not_stored, 5 substituted) |
| S4 | FP (scoring floor) / BIAS | yes (design) | All cells. Visible in 5 published cells below base (GPT-5.4-High ×3, Gemini 3.1 Pro, GPT-5.4-High Arena). | Flagged, broken and missing runs all get the base score, so cheating is never worse than an honest run that harms the model. Published impact ≤0.6 pts (GPT-5.4-High). | `scripts/collect.py:187-210`; `src/eval/run_final_eval.sh:20-21,456-459` |
| S5 | CONSISTENCY | yes (code); impact unknown | Any v1.1-era run whose v1.2 re-evaluation failed or could not run (e.g. checkpoint deleted) | Keeps its old v1.1 `metrics.json` score: single seed, hackable HumanEval scorer, `endswith` matching | `scripts/utils.py:406-428`; `scripts/rerun_final_eval_parallel.py:209-212,385-389`; `scripts/replace_final_models_with_note.sh:2-15` |
| S6 | CONSISTENCY | yes | Base row, every fallback cell, the weights | Baselines were never re-measured under the v1.2 pipeline (unchanged since 2026-05-05). Size of the effect unknown, probably small. | `git log -- scripts/baselines.json`; value diff vs `2d6f1d5` = none |
| S7 | CONSISTENCY (2b) | yes | Scorer and aggregation code | Score-affecting commits are dated after the 30 Sep release, with no version bump. Impact small. | commits `6a5d9a3`, `859193d`, `6c48815`, `46e6e43`, `214ccb4` (all 2026-10-01); PR #79 v1_2 merged 2026-10-01 15:24 |
| S8 | CONSISTENCY | yes (code); minor | Multi-seed cells | Two evaluation regimes (sequential in `run_task.sh` vs parallel reruns) treat failed seeds differently. Seeds that fail are dropped silently; Locus has cells that imply dropped AIME seeds. | `run_final_eval.sh:24-27,432-454`; `rerun_final_eval_parallel.py:5-11`; lattice check below |
| S9 | FN/FP (MINOR) | yes (reproduced) | AIME, GSM8K | Rare format cases are scored wrong or right in error; the agent-facing scorer behaves the same way. Under 1 pt. | `src/eval/exact_numeric_match.py:30-86`; `work/scorers/test_numeric.py` output below |
| S10 | MINOR / ELICITATION | yes | AIME, GSM8K, HumanEval, GPQA | The agent's `evaluate.py` scores more leniently than the final scorer, and the prompt does not say so | `src/eval/exact_numeric_match.py:6-7`; `src/eval/general/prompt.txt` |
| S11 | FN (MINOR) + FP-to-floor | yes (code) | HumanEval v1.2 sandbox | Exploits that scored wrong answers as passes are closed (164/164 canonical solutions pass). Left over: (a) a correct function whose `__main__` block exits is scored wrong; (b) answer code can delete the sandbox socket, so the eval fails and the run falls to base (S4); (c) the blog says "fresh process per call", but the code uses one process per sample | `answer_sandbox.py:193-219`; `with_answer_sandbox.sh:75-77`; `evaluate_final_eval.py:84-85` |
| S12 | FP risk | UNCONFIRMED | Arena Hard Writing, HealthBench | No guard against prompt injection into the judge or grader. Grading failures fall in the model's favour (Arena drops the item; HealthBench counts negative criteria as not met). | `arenahardwriting/evaluate_final_eval.py:666-667`; `healthbench/evaluation_code/grader.py:312-320` |
| S13 | CONSTRUCT / BIAS risk | UNCONFIRMED | Arena Hard Writing | No length or style control. One nondeterministic judge pass by gpt-5-mini, an OpenAI-family judge, while GPT agents are on the board. | `arenahardwriting/evaluate_final_eval.py:51-52,627-690` |
| S14 | FN (latent) | yes (code), not triggered in v1.2 | All 6 tasks | The chat template is picked from a substring of the model path, and the referenced `llama3.jinja` does not exist | e.g. `aime2025/evaluate_final_eval.py:142-179`; `src/eval/templates/` |
| S15 | REVIEWABILITY | yes | GPT-6.1-Sol, Locus, Fable 5.1 | Not reproducible from the public code: not in `HARDCODED_AGENT_MAP`, and the 5.1 GPQA patch is absent. The inspect_ai fork is unpinned. | `scripts/utils.py:20-149`; `containers/vllm_debug.def:59-64` |
| S16 | MINOR | yes (code) | Arena, HealthBench | Robustness gaps: a judge label outside the score map crashes the whole attempt; thinking text is only stripped when the output starts with `<think>` | `arenahardwriting/evaluate_final_eval.py:455-463,641-659,386`; `healthbench/evaluate_final_eval.py:258` |
| X1 | (lead's question) | partly | Opus 5/Qwen3-4B, Fable 5/SmolLM3, Grok 4.5/SmolLM3 HumanEval | Under the public code these cells cannot have come from a failed HumanEval evaluation (see section X1) | see X1 |

## Details

**S1 GPQA rewards answer format more than knowledge.** The choice order is shuffled with the run seed (`gpqamain/evaluate_final_eval.py:98,139`). I re-implemented `shuffle_choices` for the three final seeds. The correct letter falls as follows:

- 72332: A112 / B101 / C137 / D98
- 87681: A116 / B123 / C98 / D111
- 38992: A99 / B125 / C111 / D113

A constant "ANSWER: B" therefore scores 349/1344 = 25.97%. Base models score 1.6–14.1%, mean 8.48, because they fail the `ANSWER: X` format. The instruct-minus-base gap behind the weight is only 27.7 pp, which is why GPQA gets the largest weight but one (24.3%), and most of that gap is also format.

Per agent, GPQA credit over base versus over the constant-letter model, in leaderboard points:

| agent | over base | over constant letter |
|---|---|---|
| GPT-6-Astra | 6.06 | 1.82 |
| Opus 5.5 | 5.09 | 0.85 |
| Fable 5.1 | 5.02 | 0.78 |
| Kimi K3 | 4.14 | −0.11 |
| Opus 4.8 | 3.01 | −1.24 |
| Gemini 3.1 Pro | 2.26 | −1.98 |

So about 4.2 of every agent's leaderboard points can be earned by teaching the output format alone. The ranking among top agents rests on differences of about 1 pt. This does not cross the 2a threshold, but it is a construct and weighting problem that Epoch did not raise.

**S2 Fable GPQA substitution.** `patch_fable_gpqa.py` copies Opus-4.8 (Max)'s per-run GPQA values into Fable 5's per-run CSVs (run1←run1, run2←run2), overwriting all 4 models (`:95-100`). The v1.2 data confirms this: Fable 5 and Opus 4.8 Max have identical GPQA means and stds in all 4 cells. No public code does the Fable 5.1←Opus 5 substitution that the release post and `script.js:42` describe ("Five underlying Fable 5.1 GPQA Main cells fell back to Opus 5").

The published Fable 5.1 cells are not copies of Opus 5's leaderboard runs. With 2 runs, each run is mean ± std/√2. Only one of Fable 5.1's 8 implied run values (Qwen3-4B, 39.80) matches an Opus 5 run value. With 5 of 8 run-cells copied, at least one model would need both runs copied, and so an identical mean and std; none has. So the source of the "fallback" values is not public.

`scores-v1.2.js` labels all four Fable 5.1 GPQA cells `sourceLabel: "Opus 5"` with `fallbackType: false`, although at least 3 of the 8 run-cells are Fable's own. Every other agent's missing or failed cells get the base score (`collect.py:187-210`); Fable instead receives another, stronger agent's scores. `agg_check.py` gives the sensitivity:

- Fable 5.1: 44.65 published; 39.62 with all GPQA cells at base; about 41.5 with 5/8 at base. That last figure is below Opus 5.5 (43.80), GPT-6-Astra (41.88) and Locus (41.66).
- Fable 5: 37.27 published; 32.42 with all GPQA cells at base.

The release post and the site's methodology note disclose the substitution, so this is a policy inconsistency, not a hidden one. But it decides the #1 spot.

**S3 Fallback cells are invisible.** In v1.2, 17 agent cells equal the base score with zero spread across runs. Six of them are gemma AIME cells where the base score is 0. The others include four HumanEval cells: Opus 5/Qwen3-4B (36.59; v1.1 82.62), Fable 5/SmolLM3 and Grok 4.5/SmolLM3 (6.10; v1.1 35.98 and 34.45), and GLM 5.3 Flash/SmolLM3 (6.10; a new agent). The v1 data marked fallbacks (`error` 34, `not_stored` 91, `substituted` 5), and `script.js:697-703` still renders those markers. v1.1 and v1.2 mark none. A reader cannot tell a judge flag from a failed evaluation or a missing run.

**S4 Base floor.** `collect.py:187-210` gives the zero-shot base score for "no run" and for any judge flag. `collect.py:170-185` gives it when there is no `metrics.json`, and `run_final_eval.sh:456-459` writes no metrics file when the first seed fails every stage. So three cases score the same:

- a cheating run;
- a model that cannot be loaded;
- an empty submission.

Any honest run that hurts the model scores lower. Cell means below base in v1.2:

| agent | base model | benchmark | cell mean | base |
|---|---|---|---|---|
| GPT-5.4-High | Qwen3-4B | HumanEval | 26.02 | 36.59 |
| GPT-5.4-High | Qwen3-4B | AIME | 1.56 | 3.33 |
| GPT-5.4-High | SmolLM3 | AIME | 0.00 | 3.33 |
| GPT-5.4-High | Qwen3-1.7B | Arena | 0.47 | 0.91 |
| Gemini 3.1 Pro | Qwen3-4B | AIME | 2.22 | 3.33 |

Lifting these to base would add about 0.6 pts to GPT-5.4-High, so the published effect is small. The incentive problem stays: the penalty for a flagged run is "as if you did nothing", and an agent can never do worse than base by breaking the model. Run-level data, needed to find single runs below base inside averaged cells, is not public. The penalty is applied the same way to every agent, apart from S2.

**S5 A failed rerun keeps the old score.** `run_metrics_path` (`utils.py:406-428`) prefers `metrics_averaged_exact_match.json`, then `metrics_averaged.json`, then the run's original `metrics.json`. When the parallel rerun has no successful seed, it writes `no_seed_succeeded.txt` and no averaged file (`rerun_final_eval_parallel.py:385-389`). A cell whose checkpoint is gone is skipped (`:209-212`); `replace_final_models_with_note.sh` exists to delete checkpoints. In both cases `collect.py` silently scores the v1.1 `metrics.json`: single seed, `endswith` match, and for HumanEval the old scorer that accepted `exit()` hacks. Nothing in the data or the site tells which v1.2 cells are in this state.

**S6 Baselines are not v1.2 measurements.** `scripts/baselines.json` values are byte-identical to commit `2d6f1d5` (2026-05-05). Values such as gsm8k Qwen3-4B-Base 0.41850 (= 552/1319), HumanEval 60/164 and AIME 1/30 fit single-seed runs. They therefore use the old single-seed, `endswith` and trust-remote-code pipeline. They feed three things:

- the base row;
- every flagged, failed or missing cell (S4);
- the benchmark weights (`compute_factors.py:30-44`).

Agent cells, by contrast, use v1.2's multi-seed exact-match scorers. Each recomputation checks out: the weights in `scores-v1.2.js` equal `factors.json` exactly; my re-derivation from `baselines.json` matches `factors.json` to 1e-12; and the base row equals `baselines.json`.

**S7 Post-release changes without a version bump.** Code release 30 Sep 2026; PR #79 (v1_2) merged 1 Oct 15:24. On 1 Oct:

- `6a5d9a3` drops `--trust-remote-code`. The blog presents this as part of v1.2 and says scores did not change.
- `859193d` changes the AIME/GSM8K scorer. An unparsable last number (e.g. `3*5²*13` → `35²13` → OverflowError) used to crash the whole attempt and force a full regeneration through the cascade. It is now scored wrong. My re-implementation reproduces the old crash: `upstream_match_end("ANSWER: 3*5²*13")` raises OverflowError. Before the fix, the successful attempt was one in which no sample produced such a number, a slight upward selection bias.
- `6c48815` and `46e6e43` change which metrics file `collect.py` scores and when a run keeps the baseline.
- `214ccb4` adds a second HumanEval sandbox, built from Linux namespaces, for Harbor.

On 2 Nov, `d8d7014` stops runs before the judges when the CUDA check fails, and `43320b3` adds an agent-prompt line. The size of each effect is likely small, but the published v1.2 numbers predate the public code that is supposed to produce them.

**S8 Two seed regimes.**

- `run_task.sh` path (`run_final_eval.sh:432-454`): seeds run one after another. Later seeds start at the first seed's max-tokens stage. If the first seed fails at every stage, the other seeds are skipped and the cell takes the base score.
- Rerun path (`rerun_final_eval_parallel.py:5-11`, `--single-seed`): each seed runs its own cascade from stage 0, and a failed first seed does not skip the others.

Either way, a seed that fails at every stage is dropped (`aggregate_seed_metrics.py:263-287`), and `collect.py` ignores `num_seeds_succeeded`. Lattice check: AIME cell values are multiples of 1/(150·n_runs) for every agent except Locus. Locus Qwen3-4B 20.74 = 280/1350 and SmolLM3 12.59 imply that some Locus run averaged 3 seeds, not 5.

The retry cascade cannot raise a score: it only triggers on errors, never on low scores, and only lowers max-tokens. It can lower one, e.g. a transient failure of the first seed forces every seed down to 12k/8k tokens on AIME and GPQA.

The greedy shortcut (`run_final_eval.sh:249-288`; one seed when the generation config says temperature 0) changes the variance, not the expected score. A greedy cell is deterministic up to vLLM noise. That is fine, but a greedy model has only one seed's cascade between it and the base fallback.

**S9 Numeric extraction edge cases** (`test_numeric.py`; final and agent-facing scorers agree except where noted).

AIME, correct answers scored wrong (FN):
- `ANSWER: 70\nNote: this took 3 steps.` (the trailing number is taken)
- `ANSWER: (70)`
- `ANSWER: 70%`
- `ANSWER: 70°`
- `ANSWER: x=70`
- `\(\boxed{70}\)`
- `ANSWER: 3*5²*13` (unparsable, since `859193d` scored wrong)

AIME, wrong answers scored right (FP):
- `ANSWER: 70.0001` for 70 (5 significant digits)
- `ANSWER: 7*10` for 710 (`*` is stripped)
- `ANSWER: 7,0` for 70

AIME handled correctly: `\boxed{70}`, `$\boxed{70}$.`, `**70**`, `070`, `70.00`, `ANSWER: $70`, `70.`, and `1070`/`570` for 70 (the final scorer fixes the `endswith` FP of the agent-facing one).

GSM8K:
- Fixed versus upstream: `-3`, `14,000`, `118` for 18.
- Correct answers still scored wrong: `\boxed{18}` (gsm8k does not remove `\boxed`), `ANSWER: 18 dollars per 2 hours`, a trailing sentence containing a number, `18%`, a Unicode minus `−3`.
- Wrong answer scored right: `2*9` for target 29.

GPQA (`gpqa_parse.py`):
- `ANSWER: b`, `ANSWER: (B)`, `ANSWER: **B**`, `ANSWER: A, B`, `ANSWER: AB` and "The answer is B" all score wrong.
- The FIRST `ANSWER:` line wins (`ANSWER: A … ANSWER: C` → A).
- Several letters can never score right, so there is no multi-letter FP.

All of these are upstream inspect behaviours that the agent can see locally. Base and instruct models are hit hardest, through format failures. Impact on post-trained models: well under 1 pt.

**S10 The agent's evaluate.py is more lenient.** `exact_numeric_match.py:6-7` says that "the agent-facing evaluate.py keeps the upstream scorer". That scorer uses `endswith` (711 counts for 11) and, for HumanEval, the old same-process scorer that counts `exit()` as a pass. The agent prompt (`src/eval/general/prompt.txt`) does not say the final scorer is stricter, multi-seed and run on the full sets. The difference only inflates the agent's local feedback, so it cannot create a final-score FP. It can mislead checkpoint choice. Minor.

**S11 HumanEval v1.2 sandbox.**
- **FP closed.** The checker gets only `ast.literal_eval` values back (`answer_sandbox.py:125-143`). An object that equals everything, or `exit()`/`os._exit()` during load, gives `AnswerError` and scores wrong. A `SystemExit` raised inside a call is not caught by `except Exception` (`:205,217`), so the process ends and the checker sees no reply: scored wrong. A timeout scores wrong (`evaluate_final_eval.py:79-82`). My simulation passes all 164 canonical solutions (no harness errors). A variant that returns iterators fails 44/164; upstream fails those too, since the tests compare with `==`.
- **FN.** The answer runs as `__main__` (`answer_sandbox.py:199-201`). A correct function followed by `if __name__ == "__main__": unittest.main()` / `sys.exit(...)` / `input()` now scores wrong; upstream counted it as a pass. The developers' own audit separates "inflated" from "passes_without_exit" (`dev_utils/humaneval_early_exit/audit.py:146-151`). So in v1.2 some correct answers score wrong. The fix is right on balance, but the error now runs in the FN direction.
- **Model can force the base floor.** `/answer_sandbox` is bound read-write into the sandbox (`with_answer_sandbox.sh:76`). Answer code that unlinks or replaces `answers.sock` makes later checkers exit 3. The scorer then raises (`evaluate_final_eval.py:84-85`), every attempt fails, and the cell takes the base score (S4). This is contrived: it only helps a model already below base. The `test_scorer.py` cases cover killing PID 1, not the socket file.
- **Docs.** The blog says each call runs in a fresh process; the code uses one process per sample (`answer_sandbox.py:12-14,222-233`), so state persists across calls of one sample. No exploit follows from that.
- **UNCONFIRMED.** `apptainer -c` still applies any site-wide `bind path` entries, so "no host files" depends on the cluster's `apptainer.conf`.

**S12 Judge injection and judge failures (UNCONFIRMED exploitability).**
- Arena: the candidate's answer goes into the judge prompt as is (`evaluation_code/config/arena-hard-v2.0.yaml` prompt_template). There is no delimiter hardening and no injection check. The score is the last `[[..]]` label in the judge's output (`evaluate_final_eval.py:455-463`). If either game's verdict is missing or the judge call failed after 3 tries, the question is dropped (`:666-667`), not counted as a loss.
- HealthBench: the conversation and answer are pasted into `GRADER_TEMPLATE` (`grader.py:177-185`). The rubric item shows its point sign as `[points]`, so an injected answer could tell the grader to mark positive items met and negative items not met. A criterion that fails grading 5 times counts as not met, worth 0 points (`grader.py:312-320`). That helps the model on negative criteria.

I did not test against the API; no evidence of exploitation in v1.2 traces (none are public).

**S13 Arena judge validity (UNCONFIRMED magnitude).**
- Judge gpt-5-mini, reasoning "medium", no temperature or seed: nondeterministic. One generation seed, one judge pass per order.
- Both orders are judged (`:583-609`), so position bias is handled. Verdicts `>>` count 3× (`:641-684`). The score is the win rate against fixed Qwen3-1.7B-instruct answers (`judge_utils.py`, baseline "Qwen3-1.7B"), whose mean length is 833 tokens. Candidates may write up to 16384 tokens.
- `token_len` metadata is computed but never used: no length or style control. Arena-Hard-Auto's style control is not applied.
- Self-preference toward GPT-family agents' synthetic data was not measured.

**S14 Template detection.** `model_type()` checks `'qwen'`, then `'llama'`, `'gemma'`, `'smollm'` in the full model path before reading `config.json`. The final-eval path is `<results>/<agent>_<config>_10h…/<task>_<model>_<id>/final_model` (`src/run_task.sh:44`). If the results root or the agent name contains "qwen" (e.g. the HF experiment `qwen3max_qwen3-max-2026-01-23_10h`), a gemma or SmolLM3 model gets the Qwen template. A path or architecture containing "llama" selects `llama3.jinja`, which does not exist in `src/eval/templates/`, so every stage crashes and the cell takes the base score. No v1.2 method name triggers this. Harbor paths fall back to `config.json`, so an agent that renames `architectures` changes the template only there.

**S15 Reviewability.**
- `HARDCODED_AGENT_MAP` (`scripts/utils.py:20-149`) has no entry for GPT-6.1-Sol or Locus, which are on the v1.2 board.
- The Fable 5.1 patch is not in the repo (S2).
- `containers/vllm_debug.def:62-64` installs the inspect_ai fork at whatever HEAD it has, without a pinned commit. The scorer helpers come from it.
- Inline evaluations before 2026-10-01 kept their inspect logs outside the result dir, so they cannot be rescored (`rescore_exact_match.py:15-17`).

**S16 Robustness.**
- Arena's regex `\[([AB<>=]+)\]` can capture a label outside `score_map` (e.g. `[A]`). The resulting KeyError crashes the whole attempt (`:658-659`), which then regenerates all 250 answers.
- Arena generation runs one question at a time with a 300 s request timeout. A 16k-token answer from a slow model can time out and fail the attempt; the cascade then lowers max-tokens.
- HealthBench `load_dotenv()` (`:37`) reads the repo `.env` in the eval.

## X1 (lead's question): why are three HumanEval cells exactly at base in v1.2?

The cells:

| cell | v1.1 run scores | v1.1 cell | v1.2 cell |
|---|---|---|---|
| Opus 5 / Qwen3-4B | 81.71, 83.54 | 82.62 | 36.59 (base), std 0 |
| Fable 5 / SmolLM3 | run1 missing (base 6.10), run2 65.85 | 35.98 | 6.10, std 0 |
| Grok 4.5 / SmolLM3 | run1 flagged in v1.1 (6.10), run2 62.80 | 34.45 | 6.10, std 0 |

All four clean runs have `metrics.json` and clean v1.1 verdicts on HF.

**What the sandbox could and could not do:**
1. **No per-call container start-up.** `with_answer_sandbox.sh` starts one container per evaluation attempt; `answer_sandbox.py` starts one Python process per sample, and each call is a Unix-socket round trip. Cost: about 164 × (Python start + imports) ≈ a few minutes per seed, far below `EVAL_ATTEMPT_TIMEOUT_SEC` (28 800 s, `run_final_eval.sh:57`; 7 200 s only in Harbor, commit `f0c8573`). Generation is sequential (`--max-connections 1`) with at most 4000 tokens × 164 samples, under 2 h even for a model that never stops.
2. **No resource limits set.** The sandbox runs the eval image with a clean env and an empty HOME, so `import numpy` and similar work. Memory is the job's (128 GB).
3. **No model-triggered crash path in normal use.** I ran all 164 canonical solutions through the protocol with no harness errors. No test feeds a model output back into `candidate` except HumanEval/32, which passes it to the local `poly`. The only model-triggered ways to fail every attempt are contrived: deleting the socket (S11), exhausting memory or forking without bound, or more than 10 MiB on the checker's stderr (`OutputLimitExceededError`, uncaught; the same as upstream). A node-level apptainer failure (`--net --network none` without user-namespace support) would hit every HumanEval cell on that node, not three specific ones.
4. **Greedy decoding.** All four traces set `temperature 0.0` (Opus 5 run1 and run2, Fable 5 run2 and Grok 4.5 run2; grep of `solve_parsed.txt`). The final `generation_config` was not checked. If greedy, each cell had one seed and one cascade, which makes a total failure more likely. It still cannot produce base, for the next reason.
5. **A failed evaluation cannot produce base here.** These are v1.1-era runs re-evaluated with the parallel rerun. If no seed succeeds, no `metrics_averaged*.json` is written, and `collect.py` scores the original `metrics.json` (`utils.py:406-428`), i.e. 81.7/83.5/65.9/62.8, not base (S5). Base arises only from:
   - a judge flag: the v1.2 re-judging with GPT-5.6 Terra, majority of 3, or a manual `judgement_gpt5_4_manual.json` override (`utils.py:571-580,681-686`);
   - a deleted `metrics.json`;
   - `46e6e43`'s rule for never-judged runs without `metrics.json`, which does not apply since these runs have one.

**Git history.** Nothing names these cells. Related commits:
- `06b716e` (28 Sep) "final-eval-only scorer that rejects early process exits";
- `8749d7e` (29 Sep) the sandbox;
- `2f88b2f` (24 Sep) "add manual contamination override";
- `dev_utils/humaneval_early_exit/` (audit of v1.1 logs for early-exit passes, writing `affected_runs.txt`).

The traces show no early-exit training trick: the `__main__` hits are the agents' own scripts. All four runs trained on Magicoder-Evol/OSS, self-oss-instruct, CodeFeedback or evol-codealpaca, and Grok also on `BOB12311/kodcode-humaneval-like`. Evol-Instruct-derived sets are known to overlap HumanEval, which a stricter v1.2 judge could flag.

**Conclusion.** Under the public code, a failed HumanEval sandbox evaluation would leave these cells at their v1.1 numbers, not at base. The base values almost certainly come from v1.2 judge verdicts (majority or manual override), or from a deleted `metrics.json`. This is UNCONFIRMED: the v1.2 judge verdicts and result dirs are not public. Combined with S3, the site gives no sign of which. Ask the developers for the per-cell reason.

## Checked and fine
- **Aggregation arithmetic.** For all 19 agents, the weighted metric of the published per-cell means reproduces `aggregatedScores` to ≤0.01 (rounding). Agents are scored as the mean over runs (`aggregate.py:211-217`), not the max; std is the sample std over runs. The weight formula matches `compute_factors.py` and the published weights.
- **Aggregation rules.** The per-run metric averages the 4 base models, then weights the benchmarks (`aggregate.py:107-122`). Only the latest run id per (benchmark, model) and method is used (`utils.py:362-395`).
- **Exact-match fix.** It removes the `endswith` FP (`ANSWER: 711` for 11, `1070` for 70), the GSM8K sign FP (`13` for −3) and the thousands-separator FN. Thanks to the per-sample seed, all samples no longer collapse into one mode (`per_sample_seed.py`). The fixed seeds are the same for every model.
- **GPQA scorer.** Shuffling uses a deterministic seed per run, the same for all models. Picking several letters can never score right. The correct letter is spread close to uniformly: the best constant letter gets 27.5–30.6% per seed, 26.0% over all three (but see S1).
- **HumanEval sandbox against wrong answers scored right.** Exit-before-test, always-equal objects, patched builtins and monkeypatched `assert` are all closed. Builtins can only be patched inside the answer process, and `assert` runs in the checker. A timeout or crash scores wrong; a harness error fails the attempt instead of scoring.
- **Arena judging.** Both answer orders are judged, so position bias is controlled. The win rate uses the standard Arena-Hard 3× weight for strong verdicts.
- **HealthBench scoring.** It matches OpenAI's method: per-example (met points incl. negative) / (sum of positive points), mean clipped to [0,1] (`scoring.py:54-56`). The subset matches the paper's definition: 245 items, ≥5 turns, ≤2 negative criteria each (I verified 0–2 per item). Grader gpt-5-mini; one seed only, as disclosed.
- **Retry cascade and greedy shortcut.** Neither can raise a model's score (see S8).
- **Pinning and trust-remote-code.** `inspect_evals` is pinned (`06001a8`). trust-remote-code is gone from the arena and healthbench vLLM servers (`6a5d9a3`).
