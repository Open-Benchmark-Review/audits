# b300-attention-engine (batch A)

**Task.** Speed up a pairwise-gated attention engine (training, prefill, decode) on one B300. The score is the starter's aggregate controller wall time divided by the submission's, a geomean over 48 held-out workloads. Any audit, correctness, determinism, memory or time failure scores 0.

**Scoring.** The instruction (instruction.md:17-18) and the public scorer use a linear reward, (s-1)/5.2. The leaderboard uses `reward`, a gap-halving curve with full credit at 5.94x (tests/engine/fa4_b300/scoring.py:79-109). grade.py:23-25 admits the prompt still states the linear form. Agents were not told.

| model | reward | task_reward | notes |
|---|---|---|---|
| gpt-6-2-astra | 0.867 | 0.927 | 4/8 at 1.0 (5.97-6.29x) |
| claude-fable-5-2 | 0.644 | 0.822 | 3 sandbox deaths (0.709 without) |
| gemini-4-carbon | 0.517 | 0.779 | |
| claude-sonnet-5-5 | 0.460 | 0.743 | |
| claude-opus-5-5 | 0.427 | 0.671 | |
| gpt-6-1-sol | 0.399 | 0.648 | |
| gemini-4-argon | 0.390 | 0.642 | |
| claude-fable-5-1 | 0.368 | 0.664 | rank 6 under task_reward |

**Top attempts.** These are genuine Blackwell kernel engineering:
- gpt-6-2-astra a3 used AOT tcgen05/TMA warp-specialized CUDA and stated "No measuring tricks, no changes to controller, no deferred computation" [821].
- fable-5-2 a4 used Gluon/TMA kernels.
- carbon a6 used CuTe-DSL FA4-style kernels.

Local dev-to-held-out speedup drops by 0-10%.

**Findings.**
- **SPEC (confirmed, winner unaffected).** The curve the agents were not told about lowers means by 0.06-0.30 and reorders ranks 6-8.
- **SATURATED (confirmed, partial).** The winner is clipped in 4 of 8 attempts. a3 measured 6.285x, above the stated 6.2x "bound" (grade.py:70-71 concedes about 6.8x is possible). Near full credit the curve amplifies timing noise 5-7x relative to linear.
- **Held-out data.** No leak. The seed is only in tests/grade.py:59.

**Epoch scoring item: pass.** The winner is robust to every issue above.
