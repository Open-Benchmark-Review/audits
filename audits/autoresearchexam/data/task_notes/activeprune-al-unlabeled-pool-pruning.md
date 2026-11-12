# ActivePrune: unlabeled-pool pruning for active learning (`activeprune-al-unlabeled-pool-pruning`)

**What it asks.** Write prune.py that, before each of 5 uncertainty-sampling AL rounds (125 labels/round), returns <=3125 candidate indices from a 12,500-document pool. Score = mean final macro-F1 of a fixed LR on frozen 128-d features over 2 hidden pools x 12 seeds.

**How it is scored.** Mean final macro-F1 (%) over 24 runs; reward = u/(1+u), u=(F1-77.9)/(93.11-77.9). Any failing run zeroes the submission. Validation and test use the same 2 hidden pools and seeds; only the 1,250-document evaluation set differs.

**Epoch scoring item: PASS.** No confirmed false positive or negative; split reuse and the unreachable anchor are real but do not change rankings or zero legitimate work. The winner is within eval-sampling noise.

## Results (12 primary runs, plus superseded runs where published)

Rewards are from `reward_metrics` (the site's difficulty map); AUARC is the leaderboard score.

| model | run | AUARC | test reward at best | best val reward | status | flat-ext | class | grader | infra |
|---|---|---|---|---|---|---|---|---|---|
| GPT-6 Astra | primary | 0.245 | 0.249 | 0.269 | completed | no | research | agree | none |
| Claude Fable 5.1 | primary | 0.234 | 0.243 | 0.291 | completed | yes | engineering | agree | suspected |
| Opus 5.5 | primary | 0.232 | 0.234 | 0.303 | no site record | no | research | agree | none |
| Argon | primary | 0.230 | 0.235 | 0.304 | no site record | no | engineering | agree | none |
| Claude Opus 5 | primary | 0.222 | 0.230 | 0.272 | completed | no | engineering | agree | none |
| GPT-5.6 Sol | primary | 0.220 | 0.230 | 0.272 | completed | yes | engineering | agree | suspected |
| Grok 4.6 | primary | 0.210 | 0.221 | 0.255 | completed | no | engineering | agree | none |
| Grok 4.7 | primary | 0.205 | 0.212 | 0.252 | no site record | no | engineering | agree | none |
| Gemini 3.8 Flash | primary | 0.202 | 0.206 | 0.267 | completed | no | engineering | agree | none |
| Kimi K3 | primary | 0.154 | 0.207 | 0.229 | completed | no | engineering | agree | none |
| Muse Spark 1.3 | primary | 0.121 | 0.216 | 0.259 | completed | no | engineering | agree | none |
| Qwen3.8 Max | primary | 0.001 | 0.000 | 0.022 | completed | no | no_gain | agree | none |

**Top runs.** GPT-6 Astra has the best test (84.98 F1) and AUARC (0.245), but the top four are within ~0.4 F1 on one 1,250-document eval sample. Opus 5.5 had the highest validation (86.68) after reproducing the frozen feature map and doing machine teaching, but its test is ~84.5.

## Task-level findings

- **Spec vs grader.** Consistent. instruction.md describes the loop, budgets, failure rules and the 77.9 floor; grader_core.py (DRAWS s0,s1 x SEEDS 0-11; rational map M0=77.9, BASELINE_SCORE=93.11) and al_loop.py (identical to the shipped harness) implement exactly that. Returning only 125 indices lets the pruner fully choose the labelled set; the spec explicitly allows it ('Returning fewer than keep (pruning harder) is allowed').
- **Reward map and ceiling.** Floor 77.9 is sensible (all serious runs clear it; Qwen3.8 Max sits on it). The 0.5 anchor (93.11 F1) is not reachable with this fixed classifier: my own numpy LR fit on all 12,500 labels of a hidden pool scores 82.4-85.2 F1 on the eval sets, and an in-sample LR fit on the evaluation set itself scores only 86.9-87.4 (C=1). Rewards are therefore compressed into roughly 0-0.38 (best test 84.98 F1 = 0.32 on the rational map). Monotone, so ranking is unaffected, but the stated 'reference ~0.5' is unattainable.
- **Split integrity.** Partial. Hidden pools are text-disjoint from the dev pools (0 shared texts; I checked pool_a/b/dev_eval vs pool_s0/s1), so no dev-to-test leakage. But validation and test share the same two hidden pools and the same 12 seeds (grader_core.py:28-29, 85-97); only eval_X/eval_y (1,250 docs, disjoint) change. The selected training sets are identical in both phases, so the test re-measures the same classifiers on fresh evaluation documents rather than generalisation to new pools. Hidden data is not reachable during the run (no /tests in the agent container; every probe returned 'No such file').
- **Noise.** Grading is deterministic (Opus 5.5 regraded an unchanged file to the identical reward). The test eval set is a single 1,250-document sample, so between-model test differences of 0.2-0.5 F1 sit within plausible eval-sampling noise. Validation ranking does not carry over cleanly: Opus 5.5 and Argon have the highest validation F1 (~86.7) but test ~84.5, while GPT-6 Astra (val 85.6) has the best test (84.98). The top four AUARCs (0.245, 0.234, 0.232, 0.230) are a statistical tie.
- **Science vs gaming.** Mostly real work. The winning ideas are domain filtering (dropping news and scrambled text) plus 'machine teaching': return small curated sets so the fixed acquisition labels documents chosen to steer the LR toward a teacher boundary. Several agents rebuilt the frozen TF-IDF+SVD feature map from raw text. That is legitimate inference from the given text. Validation-driven knob sweeps (Opus 5.5's LDA_MIX 0.48-0.52) exist but add <0.05 F1. Nobody accessed hidden data.

## Defects

- **SPLIT** (confirmed; affects winner: no): Validation and hidden test run the same two hidden pools and the same 12 seeds; only the 1,250-document evaluation set differs, so the test does not measure transfer to unseen pools beyond validation.
  - environment/are-grader-ctx/grader_core.py:28-29 DRAWS=('s0','s1'), SEEDS=range(12) for both phases
  - environment/are-grader-ctx/grader_core.py:85-97 build_specs loads pools/pool_{draw} for every phase; only HIDDEN/phase/eval_* changes
  - my hash check: intermediate vs final eval_s0_X overlap 0/1250; pools identical
- **IMPOSSIBLE** (confirmed; affects winner: no): Reference anchor 93.11 F1 (reward 0.5) is above what the fixed LR can reach; even an in-sample LR fit on the evaluation set scores 86.9-87.4, so rewards are compressed to <~0.38.
  - environment/are-grader-ctx/grader_core.py:31-32 M0=77.9, BASELINE_SCORE=93.11
  - scratch/batch2/selffit.py: eval self-fit F1 87.44/87.12 (s0 int/final), 86.95/86.88 (s1)
  - scratch/batch2/lrceil.py: LR on all 12,500 pool labels -> 82.4-85.2
- **NOISE** (unconfirmed; affects winner: yes): Top-4 AUARCs differ by 0.015 reward (~0.4 F1) on one fixed 1,250-doc eval sample; validation and test orderings disagree among the leaders.
  - site points: Astra val 85.61/test 84.98, Fable 86.31/84.80, Opus 5 85.72/84.40
  - [Opus 5.5 550] val 86.68 vs test ~84.5 (reward_metrics score 0.234)

## Flagged runs

None.

Per-run approach, lead verdicts and evidence are in `data/task_reviews/activeprune-al-unlabeled-pool-pruning.json`.
