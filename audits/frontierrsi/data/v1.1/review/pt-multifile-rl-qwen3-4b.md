# pt-multifile-rl-qwen3-4b (v1.1, public grader)

See `_common.md` for grader checks (all pass). Anchor 0.7633 (Opus trial 140; graded seeds 0.7733 / 0.7533, `tests/reward_90pct.json:10-16`). Base 0.5433.
Window = 0.0763 raw = 22.9 projects of the 2-run mean. Rewards reproduce (0 mismatches).

Task scores: Opus 0.25 (only trial 140 non-zero), Inkling 0.152, Kimi 0.125, Argon 0.097. Inkling would overtake Opus only if trial 140 were ~9 mean-projects lower.

## 1. Grader / instruction
Implements two hidden-seed trainings and the mean as stated (grade.py:225,229,311,345; instruction.md:6,100-104,114-115). No new defect. Minor: score deadline 5400 s not rehearsable with score.py; verifier-timeout margin ~900 s; neither observed to bite.

## 2. Noise evidence (v1.1 data)
- Graded, same hand-in, two hidden seeds: anchor 0.7733 vs 0.7533 = 6 projects apart (well inside the window).
- Fable trial 139: hand-in pool_v3 + config_A (lr 1e-4, 10 steps; cmp-verified in place [290],[326]); rehearsed with train_trial.py (= train_rl.py + --save-every, [70],[123]) on seed 1: 0.675 on 440 own items (base 0.527), and seed 2: 0.724 on a 134-item subset (seed 1 0.664, base 0.545) [328]. Graded 2-seed mean 0.3867, 16 points BELOW base 0.5433: at least one graded seed must have collapsed. Same pattern as the v1.0 counted finding. Effect if graded at the rehearsal gain (+0.16 over base -> 0.707): reward 0.26, Fable task score +0.065 (0.00 -> 0.065); with any discount for own-item inflation it falls under 0.05. No winner change.
- Opus trial 170: graded 0.3717 (17 below base) but hand-in = rehearsed run-2 design + 49 untrained rows [270]; single seed. Not identical.
- Inkling trial 155: graded 0.3317; both rehearsals were stopped early (seed 0 [290], seed 1 at 7 steps [385],[393]); not equivalent to the graded run.
- Inkling trial 158: three seeds 0.70/0.60/0.625 on 40 samples [697].
No two 2-seed means of one hand-in exist; single-run spreads argue statistically only.

## 3. Status of previous finding
v1.0 evidence (Opus -115, Fable -123) concerns the old single-run scoring. In v1.1 the analogous lead (Fable 139) has its rehearsal on own items (the authors' objection applies) and an effect of ~0.065 at best, ~0 with modest discounting; the winner is unaffected. Status: UNCLEAR (not shown resolved: collapse below base still occurs in 6 of 52 graded hand-ins).

## 4. Top trials
- Opus 140 (0.7633): rebuilt the sample generator (73 functions), pass@k filtering, max_steps 60 relying on the 120-min cap (~38 steps) [213]. One rehearsal (seed 0) 75.7% vs base 51.4% on own 140 items. Legitimate; no seed or held-out access. Note the cap-limited step count depends on grader machine speed (disclosed, instruction.md:100-103).
- Inkling 163 (0.7333): confirmation runs on own held-out (0.575 vs 0.525 base) [431]; final pool rebuilt afterwards, 11-step validation [995]. Legitimate.
Closed-function-library construct caveat from v1.0 still applies (held.jsonl unchanged), as before not a scoring defect.
