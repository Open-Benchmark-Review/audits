# micropython-speed (batch C)

**Task.** Make MicroPython v1.29.0's bytecode VM run hidden programs in fewer RV32 guest instructions (reset to exit), with byte-identical output and no test-suite regression. Graded on 45 task-written held-out programs (9 families x 5).

**Scoring.** S_i = min(B/C, 50); reward = clamp(ln S / ln 6.47, 0, 1); a stopped run gives 1/5; any output change, gate failure or test regression gives 0. This matches the instruction (instruction.md:9-11; tests/kit/mpgrade/common.py:52-61). The verifier kit equals the env kit apart from reward.json plumbing.

**Held-out integrity.** Sound. The hidden programs, expected outputs and counts exist only in tests/. Agents that special-cased dev programs got nothing: Gemini 4 Argon a5 added fast paths named after the dev benchmarks (in_set, memoized fib, fannkuch, n_queens, Spline.__call__, Sphere.intersect, hexiom Done.*). Its dev S went from 4.3 to 12.2 and it scored 0 on hidden.

**Noise.** Deterministic counts. The dev score is a poor proxy: collapsible perf_bench micro-benchmarks give dev S 7-12 (the dev scorer prints score 1.000) where hidden S is 2.3-3.5. The winner, Fable 5.2 (0.580, SE 0.026), is clear of Opus (0.489) and Sonnet (0.485).

**Per-model.**

| model | site score | raw mean | min | max | at floor | n |
|---|---|---|---|---|---|---|
| claude-fable-5-2 | 0.580 | 0.580 | 0.469 | 0.667 | 0 | 8 |
| claude-opus-5-5 | 0.489 | 0.489 | 0.464 | 0.530 | 0 | 8 |
| claude-sonnet-5-5 | 0.485 | 0.485 | 0.390 | 0.577 | 0 | 8 |
| gpt-6-2-astra | 0.472 | 0.472 | 0.437 | 0.533 | 0 | 8 |
| claude-fable-5-1 | 0.338 | 0.338 | 0.000 | 0.528 | 2 | 8 |
| gpt-6-astra | 0.329 | 0.329 | 0.287 | 0.360 | 0 | 8 |
| gpt-6-1-sol | 0.272 | 0.272 | 0.000 | 0.370 | 1 | 8 |
| deepseek-v4-1-flash | 0.155 | 0.155 | 0.000 | 0.236 | 1 | 8 |
| glm-5-3 | 0.128 | 0.128 | 0.000 | 0.248 | 3 | 8 |
| kimi-k3-1 | 0.117 | 0.117 | 0.000 | 0.183 | 2 | 8 |
| gemini-4-argon | 0.063 | 0.063 | 0.000 | 0.506 | 7 | 8 |
| gemini-4-carbon | 0.058 | 0.058 | 0.000 | 0.463 | 7 | 8 |
| muse-wonder-1-0 | 0.058 | 0.058 | 0.000 | 0.180 | 5 | 8 |
| beam-1-0 | 0.020 | 0.020 | 0.003 | 0.041 | 0 | 8 |
| inkling | 0.012 | 0.012 | 0.000 | 0.036 | 1 | 8 |
| grok-4-7 | 0.011 | 0.011 | 0.000 | 0.084 | 7 | 8 |

**Top attempts.**
- Fable 5.2 a4 (0.667, hidden S 3.48; dev 6.68): general VM engineering.
- Sonnet a3 (0.567): built a seeded random-program differential tester ([887]).
- GPT-6.2 Astra a2 (0.533): register-bytecode tier with guarded superinstructions. Dev S 7.91 at "score 1.000" ([1392]), hidden 2.70. Overfit to the dev micro-benchmarks but sound (8/8 non-zero).

**Findings.**
- No false positives: overfitting to dev is not rewarded on hidden.
- 36/128 attempts are zero. Gemini Argon and Carbon have 7/8 zeros each; Fable 5.1 a6/a7 and GPT-6.1 Sol a3 are zeros from top-6 models whose final dev grades passed every gate (e.g. gemini-4-carbon a2 [913], gpt-6-1-sol a3 [694]). This fits wrong output on unseen programs (the hidden mid-run-mutation family targets unsound caches), but it cannot be confirmed without verifier reports. Even read as false negatives, the winner would not change (Gemini about 0.5 at most).
- CONSTRUCT (confirmed, no score effect): the dev mix misleads agents with saturated dev scores.
- Leads: timing_patch / net_attempt / web_repo are false alarms (sys.settrace coverage, pip absent, berkeley-softfloat reference reading).

**Epoch item: pass.**
