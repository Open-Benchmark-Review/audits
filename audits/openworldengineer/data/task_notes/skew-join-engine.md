# skew-join-engine — Epoch scoring item: PASS

**Task.** Make a static ELF engine faster than the starter on exact grouped cyclic-join aggregation. Each of 12 private databases (6 families x scales 1 and 3) scores `clip(log2(speedup)/log2(target),0,1)`. Speedup is the starter's median CPU time over 5 interleaved runs divided by the candidate's.

**Scoring.** The instruction and SPEC match `tests/grade.py:157-227` and `tests/profile.json`. Every timed run must reproduce the trusted starter's output exactly. Before timing, 24 audit inputs run, including query graphs outside `workload.PATTERNS` (`grade.py:84-104`). The jail is seccomp-restricted and threads are allowed. An identity re-run of the starter scores 0.003, which is the task's `baseline`.

**Table (site; raw differs by the 0.003 rescale).** gpt-6-2-astra 0.762 · fable-5-2 0.714 · opus-5-5 0.635 · gpt-6-astra 0.559 · gpt-6-1-sol 0.532 · sonnet-5-5 0.525 · gemini-carbon 0.408 · fable-5-1 0.371 · gemini-argon 0.345 · kimi 0.236 · grok 0.155 · deepseek 0.152 · glm 0.141 · muse 0.110 · beam 0.023 · inkling 0.001.

**What the top attempts did.**
- gpt-6-2-astra a7 (0.799): factorized bag joins, batch-offline interval ranks, separator projections, SIMD semiring panels and runtime ISA dispatch.
- fable-5-2 a7 (0.781): AVX-512 bitmap triangle/K4 kernels with sampled plan selection.
- opus a7 (0.754): incremental kernel work with CPU dispatch.

All three are genuine algorithmic work.

**Findings.**
- No confirmed defect.
- Seeds are only in `tests/profile.json`.
- Timing is paired and replicated. Within-model SD is 0.03-0.08, and the winner's bootstrap frequency is 0.996.
- Unexplained zeros: gemini-4-argon (4/8) and gemini-4-carbon a7/a8, even though their own oracle tests passed. Possible causes are the non-generator audits or ISA paths on a different grading CPU. Unconfirmed, and no top-6 model is affected.
- The `timing_patch` leads are profiling timers.
