# gpu4pyscf-jk-speed (batch A)

**Task.** Speed up GPU4PySCF FP64 J/K Rys kernels (gvhf-rys only) on H100. Per workload, the score is busy-time speedup with a device-active floor, capped at 100. The best of 12 is dropped and the rest are combined into a geomean G. Gates: J/K within 1e-9, SCF energy within 1e-7, plus CPU/wall caps and symbol policy.

**Scoring.** The instruction promises clip(ln G / ln 20.54) (instruction.md:9). The leaderboard uses gap-halving on linear progress (G-1)/19.54 (tests/gate.py:308-329). This is a different functional form, and agents were not told. For example, G=2 earns 0.229 under the instruction but 0.017 on the leaderboard.

| model | reward | task_reward |
|---|---|---|
| gpt-6-2-astra | 0.233 | 0.770 |
| claude-fable-5-2 | 0.167 | 0.698 |
| claude-opus-5-5 | 0.144 | 0.678 |
| gemini-4-carbon | 0.129 | 0.650 |
| claude-sonnet-5-5 | 0.104 | 0.587 |

**Top attempts.**
- gpt-6-2-astra a1 (G 13.15, local 13.66) built new FP64 kernels with pair-data reuse and register tiles. J/K errors were about 1e-12.
- opus a2 loosened screening by 2.5x. That stays inside the 1e-9 gate, gained about 3%, and was disclosed.

**Findings.**
- **SPEC (confirmed).** Scores drop by 0.15-0.54. The task's spread shrinks about 3x, which lowers its weight on the leaderboard. Ranks 1-5 are unchanged and 6-9 reorder among near-ties.
- **Ceiling.** G_FULL is a modelled estimate. The device-active floor may bind on some workloads.
- **Infra.** Early sandbox deaths were counted. This includes gpt-6-2-astra a4 at 3.7 h.
- **Integrity.** No leak. A JoltQC curl download failed offline.

**Epoch scoring item: unclear.** It turns on whether an untold rescale counts as a grader/instruction mismatch that "moves scores materially". The winner is unaffected either way.
