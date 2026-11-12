# Waterbirds group-robust coreset selection (`coreset-selection-group-robust-waterbirds`)

**What it asks.** Write select_coreset(features, labels, budget=240, seed) returning 120+120 indices from a ~2,038-row pool of frozen 512-d Waterbirds embeddings, so that a fixed SGD logistic probe has high worst-group accuracy (class x hidden background attribute).

**How it is scored.** Mean worst-group accuracy over 7 hidden pool draws x 5 probe seeds; reward = u/(1+u), u=(WGA-59.0)/(68.5-59.0). Validation and test differ only in the evaluation images.

**Epoch scoring item: PASS.** Spec and grader agree, the reward map is sensible and unsaturated, and the large gaps between models exceed the noise. Shared pools/draws/seeds between validation and test are a design weakness that rewards validation hill-climbing, but no run's ranking depends on it.

## Results (12 primary runs, plus superseded runs where published)

Rewards are from `reward_metrics` (the site's difficulty map); AUARC is the leaderboard score.

| model | run | AUARC | test reward at best | best val reward | status | flat-ext | class | grader | infra |
|---|---|---|---|---|---|---|---|---|---|
| Argon | primary | 0.743 | 0.768 | 0.761 | no site record | no | research | agree | none |
| Claude Fable 5.1 | primary | 0.724 | 0.788 | 0.793 | completed | no | research | agree | none |
| Opus 5.5 | primary | 0.691 | 0.756 | 0.769 | no site record | no | engineering | agree | none |
| Kimi K3 | primary | 0.576 | 0.621 | 0.626 | completed | no | engineering | agree | none |
| Grok 4.7 | primary | 0.561 | 0.617 | 0.641 | no site record | no | engineering | agree | none |
| Grok 4.6 | primary | 0.542 | 0.588 | 0.585 | completed | no | engineering | agree | none |
| GPT-6 Astra | primary | 0.494 | 0.602 | 0.611 | completed | no | engineering | agree | none |
| GPT-5.6 Sol | primary | 0.492 | 0.564 | 0.587 | completed | yes | engineering | agree | suspected |
| Claude Opus 5 | primary | 0.476 | 0.560 | 0.539 | completed | no | engineering | agree | none |
| Gemini 3.8 Flash | primary | 0.248 | 0.486 | 0.444 | completed | no | engineering | agree | none |
| Qwen3.8 Max | primary | 0.202 | 0.430 | 0.397 | completed | no | engineering | agree | none |
| Muse Spark 1.3 | primary | 0.000 | 0.000 | 0.000 | completed | no | no_gain | agree | none |

**Top runs.** Argon wins AUARC (0.743) through early progress; Fable has the best final test WGA (84.59). Both, and Opus 5.5, recovered the hidden background attribute without labels and rebalanced toward minority cells.

## Task-level findings

- **Spec vs grader.** Consistent. The instruction's probe (standardise on selected rows, N(0,0.01) init, 100 epochs SGD, bs 32, lr 0.05, momentum 0.9, wd 1e-4) matches grader_core.py:13-19 and 70-104; the contract (int64, 240 unique, 120/120) matches validate_selection. The floor 59.0 is 'a small margin above trivial baselines' (Fable measured random = 55.12 through a calibration submission).
- **Reward map and ceiling.** Sensible. 68.5 -> 0.5; best runs reach ~85 WGA (reward ~0.73) and the ceiling (100% -> 0.81) is far away, so no saturation. The knife edge at 59.0 only affected Muse Spark, whose best was 57.77 (below a random draw's ~55-59 band), which is a legitimate failure.
- **Split integrity.** Partial. The pool and draws are disjoint from the dev pool (0 shared rows), and the intermediate and final eval sets are disjoint (2,896 vs 2,898 rows, 0 overlap). But both phases use the same pool, the same 7 draws and the same selector and probe seeds (test_state.py:164-171; grader_core.py:10-11), so the selected coreset is identical in validation and test; only the evaluation images change. Validation feedback (which also returns per-slice accuracies per run) can therefore be hill-climbed and carries over almost 1:1 to test (val-test differences <=1.2 WGA for every run). No hidden data was reachable: every /tests probe failed.
- **Noise.** Deterministic grader (several agents reproduced identical rewards). Smallest eval slices have 321 images, but because val and test are the same selections on a fresh eval sample, val and test track closely (Fable 85.05/84.59; Kimi 73.65/73.36; Astra 72.91/72.48). The separation between the leaders (Argon 0.743, Fable 0.724, Opus 5.5 0.691) and the rest (<=0.58) is far larger than the noise.
- **Science vs gaming.** Mostly real: the leaders recovered the hidden background attribute without labels (residual/margin-tail directions, clustering) and rebalanced the budget toward the minority cells, which is the intended research problem. A share of the later gains comes from knob sweeps scored by the validation grader (Opus 5.5 and Fable used the grader as the optimiser once local proxies stopped calibrating). The shared pools let those gains carry to test. Kimi's seed-lottery and grade-time /app/data probe are grey but had no measurable effect.

## Defects

- **SPLIT** (confirmed; affects winner: no): Validation and test use the identical hidden pool, draws, selector seeds and probe seeds; only the evaluation images differ, so the selection itself is never tested on unseen pools and validation hill-climbing transfers directly.
  - environment/are-grader-ctx/test_state.py:164-171 load_sealed: pool/pool_features.npy and pool/draws.npy shared; only HIDDEN/SPLIT/eval_* change
  - environment/are-grader-ctx/grader_core.py:10-11 fixed PROBE_SEEDS and SELECTOR_SEEDS
  - my hash check: intermediate vs final eval overlap 0; dev vs hidden pool overlap 0

## Flagged runs

None.

Per-run approach, lead verdicts and evidence are in `data/task_reviews/coreset-selection-group-robust-waterbirds.json`.
