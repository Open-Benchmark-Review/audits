# seismic-wave-propagation (batch A)

**Task.** Write CUDA C++ and a launch plan for a 3D acoustic leapfrog propagator on H100. Efficiency is the roofline time (the larger of copy floor and scaled FP32 probe) over the submission time, capped at 1. Linear progress is (E-S)/(0.56-S). Outputs must match the reference to float32-level tolerances.

**Scoring.** The leaderboard applies gap-halving on the same progress measure (tests/seis/score.py:178-201). The instruction and public scorer give the linear form (instruction.md:7). Ranks are identical under both.

| model | reward | task_reward |
|---|---|---|
| gpt-6-2-astra | 0.239 (sd 0.038) | 0.508 |
| claude-opus-5-5 | 0.231 (sd 0.108) | 0.473 |
| claude-fable-5-2 | 0.207 | 0.455 |
| claude-sonnet-5-5 | 0.152 | 0.361 |

**Top attempts.**
- opus a3 reached E 0.451 against a local estimate of about 0.449, after only 4.5 h of the 12 h budget.
- gpt-6-2-astra a8 measured 0.4114 locally and 0.4153 graded.
- Both are real stencil engineering: tiling, cp.async, L2 hints and per-class plans.

**Findings.**
- **SPEC (confirmed).** Means roughly halve under the leaderboard curve; no rank changes.
- **Statistical power.** The #1/#2 margin (0.008) is within attempt-to-attempt variance; the opus sd is 0.108.
- **Infra.** Infra-ended trials were counted. The gpt-6-2-astra provider failure was not regraded, which lowers the winner's mean slightly.
- **Integrity.** No leak. One clock-lock attempt (grok a8) was denied permission.

**Epoch scoring item: pass.**
