# pt-interfaceport-easy-rl-qwen3-4b (v1.1, public grader)

See `_common.md`. Anchor 0.5817 (Carbon trial 150; graded seeds 0.5467 / 0.6167, `tests/reward_90pct.json:10-16`). Base 0.3167.
Window = 0.0582 raw = 17.5 projects of the 2-run mean. Rewards reproduce.

Task scores: Carbon 0.25, every other model 0. The anchor is an outlier: next trial (Opus 181, 0.50) is 24.5 projects lower and 7 projects below the zero line (0.5235).

## 1. Grader / instruction
Same code as multifile (grade.py:225,229,311,345; instruction.md:6,106-110,120-121; score deadline 7200 s, task_config.json:10; verifier timeout 36900 s vs worst case 36000 s). No new defect.

## 2. Noise evidence
- Graded, same hand-in, two hidden seeds: 0.5467 vs 0.6167 = 21 projects apart, wider than the 17.5-project window. This is the grader's own data, but each value is a single run; the reward is their mean. With single-run SD ~0.05, the SD of a 2-run mean is ~0.035 (~10 projects): a statistical estimate only.
- Opus trial 181 [494]: same recipe (64/step), seed 0 vs seed 1: 0.72 vs 0.59 on 88 own items, 0.73 vs 0.56 on 179, 9/10 vs 4/10 on the samples. Hand-in differs (128/step + untested rows).
- Kimi trial 164 [662]: exact hand-in, seed 2 40/94 vs seed 1 47/94 (base 35/94). Astra trial 139 [632],[666]: 37/60 vs 31/60.
No two 2-seed means of one hand-in.

## 3. Status of previous finding
v1.0 finding (Kimi -148 84 vs 60/110 at one seed; Argon/Astra 129/129 tie) does not carry over: there is no tie now, and the winner (Carbon) leads by an outlier trial that is 24.5 projects above the next. Overturning it would need another model's hand-in to gain 7+ projects of mean, or the anchor hand-in to be re-scored, and no direct evidence shows either. Status: UNCLEAR (the 2-seed noise is plausibly comparable to the window, but only statistically).

## 4. Top trials
- Carbon 150 (anchor): 374 own projects, pass@8 filtering, standard prompts; trial runs with seeds 0/1/2/42 on successive pools [51],[124],[156],[179]; max_steps changed to 26 after the last rehearsal [196] (so the hand-in was not exactly rehearsed). Legitimate.
- Opus 181 (0.50): generator from 56 own projects + sample variants + the 10 samples themselves in the pool [494]. Using samples is allowed. Legitimate.
