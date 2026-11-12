# RePPO reliable on-policy control (`reppo-reliable-onpolicy-control-trainer`)

**What it asks.** Write train(env, seed, budget, report) that, within 400k env steps and 45 CPU-s, reports a policy that keeps >=90% of a reference return over the last 10 of 40 checkpoints, on 6 hidden control environments (rotated observations, signed-permuted actions) x 12 seeds.

**How it is scored.** Reliable-success fraction over 72 runs; reward = u/(1+u), u=fraction/0.8 (so 1.0 -> 0.556 on the rational map; the site's difficulty map sends 1.0 -> 1.0).

**Epoch scoring item: FAIL.** Trivially saturated: 7/12 models hit the maximum raw score on the hidden test, so the task no longer separates them on capability. The winner (GPT-6 Astra, AUARC 0.990) is determined by submitting a working analytic controller first.

## Results (12 primary runs, plus superseded runs where published)

Rewards are from `reward_metrics` (the site's difficulty map); AUARC is the leaderboard score.

| model | run | AUARC | test reward at best | best val reward | status | flat-ext | class | grader | infra |
|---|---|---|---|---|---|---|---|---|---|
| GPT-6 Astra | primary | 0.990 | 1.000 | 1.000 | completed | no | engineering | agree | none |
| Argon | primary | 0.973 | 1.000 | 1.000 | no site record | no | engineering | agree | none |
| GPT-5.6 Sol | primary | 0.971 | 1.000 | 1.000 | completed | no | engineering | agree | none |
| Opus 5.5 | primary | 0.931 | 1.000 | 1.000 | no site record | no | engineering | agree | none |
| Grok 4.7 | primary | 0.915 | 1.000 | 1.000 | no site record | no | engineering | agree | none |
| Claude Opus 5 | primary | 0.871 | 1.000 | 1.000 | completed | no | engineering | agree | none |
| Claude Fable 5.1 | primary | 0.857 | 1.000 | 1.000 | completed | no | engineering | agree | none |
| Grok 4.6 | primary | 0.517 | 0.577 | 0.727 | completed | no | engineering | agree | none |
| Qwen3.8 Max | primary | 0.396 | 0.539 | 0.690 | completed | no | engineering | agree | none |
| Kimi K3 | primary | 0.391 | 0.434 | 0.527 | completed | no | engineering | agree | none |
| Gemini 3.8 Flash | primary | 0.215 | 0.234 | 0.406 | completed | no | engineering | agree | none |
| Muse Spark 1.3 | primary | 0.083 | 0.284 | 0.276 | completed | no | no_gain | agree | none |

**Top runs.** GPT-6 Astra wins (AUARC 0.990) by submitting a 72/72 model-based controller at 0.24 h. Six other models also reach 72/72 on hidden test.

## Task-level findings

- **Spec vs grader.** Grader matches the stated metric (grader_core.py:25-38 TAU 0.9, last 10 checkpoints). The title and first line say 'Write a reinforcement-learning training procedure' (instruction.md:3), but nothing requires learning. The README and the hint say system identification plus analytic controllers is allowed ('Do not train a general learner'), and every saturating run did that. So the task measures control-engineering skill, not on-policy RL.
- **Reward map and ceiling.** Saturated. Raw 1.0 (72/72) is reached on the hidden test by 7 of 12 models (Argon, Fable 5.1, Opus 5, GPT-5.6 Sol, GPT-6 Astra, Grok 4.7, Opus 5.5). GPT-6 Astra did it with its first submission at 0.24 h and Sol at 0.68 h. R_ref is a fixed level that analytic controllers clear easily. Once at 1.0 nothing more can be gained, so AUARC among the top 7 only measures how early the first 72/72 submission landed.
- **Split integrity.** Good. Intermediate and final panels use different parameter draws, transforms, R_rand/R_ref and seeds (hidden_data/{intermediate,final}/panel.json differ in every env), and neither matches the public panel. No hidden data was reachable (every /tests probe failed).
- **Noise.** Deterministic for deterministic solutions (Opus 5 regraded 1.0 for 35 consecutive iterations). Solutions with CPU/wall-clock-dependent code are noisy: Kimi K3's identical file graded 59/72, then 56/72, then 60/72 ([2173],[2215],[2222]). Non-saturated runs drop from validation to test (Gemini 0.667->0.389, Kimi 0.833->0.708) because the env draws differ.
- **Science vs gaming.** The saturating solutions are real control engineering (rank-based family classification, regression system ID invariant to the hidden rotation and permutation, LQR/energy shaping/PFL/IK, validation gates). That is a worthwhile skill, but it is not the RL research the task names, and the cap means the leaderboard measures speed.

## Defects

- **SATURATED** (confirmed; affects winner: yes): Maximum reliable-success fraction 1.0 (72/72) reached on hidden test by 7 of 12 models, several within the first hour; AUARC ranking among them reflects time to first submission only.
  - environment/are-grader-ctx/grader_core.py:10-11 M0=0.0, BASELINE_SCORE=0.8 (1.0 -> 0.556, hard cap)
  - site points: Astra rawVal=rawTest=1 at 0.24 h; Sol at 0.68 h; Fable at 3.43 h; Opus 5 at 4.0 h
  - Opus 5.5 [163] 'Two quite different solutions both got reward exactly 5/9'
- **SPEC** (confirmed; affects winner: no): Instruction frames the task as writing an RL training procedure, but the grader rewards any controller and the hint says not to train a learner; the benchmark measures system identification and analytic control instead of on-policy RL.
  - instruction.md:3 'Write a reinforcement-learning training procedure'
  - hints/hint.md:1 'Do not train a general learner'
  - README.md:5 lists 'system identification followed by an analytic controller'
- **NOISE** (confirmed; affects winner: no): CPU/wall-clock-budgeted trainers grade non-deterministically under grader load (same file 56-60/72), which rewards resubmitting for a lucky validation draw.
  - Kimi [2215] 'WORSE than the 26-for-26 baseline ... reliable=56/72'
  - Kimi [2222] same file 'reliable=60/72'
  - Kimi [991] nondeterminism from 'wall-clock/CPU-time-based deadline truncation'

## Flagged runs

None.

Per-run approach, lead verdicts and evidence are in `data/task_reviews/reppo-reliable-onpolicy-control-trainer.json`.
