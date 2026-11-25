# int4-decode-attention (batch A)

**Task.** Write restricted Triton kernels plus a launch plan for GQA decode over an int4 paged KV cache on H100. Efficiency per class is the floor read time over (time x roof), capped at 1, with E and S as geomeans over 10 hidden draws. Correctness requires relative L2 error within 1% per head. A kernel more than 1.05x faster than the floor makes the trial error out rather than score.

**Scoring.** The instruction states a linear reward, (E-S)/(1-S) (instruction.md:7). The leaderboard uses gap-halving on the same progress measure (tests/kvattn/score.py:9-12,92). Agents were not told.

| model | reward | task_reward |
|---|---|---|
| gpt-6-2-astra | 0.726 | 0.884 |
| claude-opus-5-5 | 0.627 | 0.840 |
| claude-fable-5-2 | 0.596 | 0.826 |
| claude-sonnet-5-5 | 0.566 | 0.814 |
| gpt-6-astra / gpt-6-1-sol | 0.470 / 0.467 | 0.745 / 0.749 (swap) |

**Top attempts.**
- gpt-6-2-astra a4 used inline-PTX int4 MMA with bulk async copies.
- opus a8 used cp.async, partitioning, and evict-first L2 hints that avoid writing back the timer's dirty flush lines. This is legal, and the floor is timed under the same flush. Its local estimate of 0.91 matched the graded task_reward of 0.913.
- fable-5-2 a1 used mma.sync kernels with conflict-free layouts.

**Findings.**
- **SPEC (confirmed).** The curve is monotone. Ranks 5 and 6 swap; the winner is unchanged.
- **Infra.** Infra-ended trials were counted. argon a2 stalled at 1.2 h and scored 0.
- **Integrity and noise.** No leak, and no timing manipulation. Inline asm is permitted (plan.py:68).

**Epoch scoring item: pass.**
