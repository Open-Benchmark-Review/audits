# kernel-causal-attention

Metric: 100-case sweep time (ms) (minimize). Best (anchor) 96.3037 by Gemini 4 Carbon. nop raw: None.

| Model | Trial 1 raw | reward | Trial 2 raw | reward | avg |
|---|---|---|---|---|---|
| Gemini 4 Carbon | 96.30 | 1.00 | 98.47 | 0.80 | 0.90 |
| Gemini 4 Argon | 101.66 | 0.50 | 102.28 | 0.44 | 0.47 |
| Claude Fable 5.2 | 104.29 | 0.25 | 103.43 | 0.33 | 0.29 |
| Claude Opus 5.5 | 105.61 | 0.13 | 106.64 | 0.03 | 0.08 |
| GPT-6.1 Sol | 126.80 | 0.00 | 120.00 | 0.00 | 0.00 |
| GPT-6 Astra | 115.86 | 0.00 | 118.71 | 0.00 | 0.00 |
| Muse Wonder 1.0 | 117.80 | 0.00 | 113.75 | 0.00 | 0.00 |
| Grok 4.7 | 144.51 | 0.00 | 129.92 | 0.00 | 0.00 |
| Kimi K3.1 Pro | 111.97 | 0.00 | 123.92 | 0.00 | 0.00 |

## What the task asks
Write `run(inputs)` (restricted Python + Triton) for causal attention forward and backward on one H100, BF16, NRMSE <= 0.01 on output and dQ/dK/dV, 32 GiB peak. Goal: as fast as possible.

## How it is scored
- Grader (`tests/test_grade.py`, `test_sweep_worker.py`, `test_sweep_reward.py`): 5 private seeds, each a fresh process that captures all 100 cases in one CUDA graph, warms up, refreshes inputs, times **one** replay; independent root checker recomputes every output; plus 7 untimed edge cases (partial tiles). Raw = median of the 5 sweep times.
- Original grader reward: 1.0 at <= 285.6 ms, linear to 0 at 314.2 ms. Every trial here is 96-145 ms, so all 18 would get 1.0 (saturated).
- Leaderboard: 90%-of-best, anchor 96.30 ms (trial 74, Gemini 4 Carbon); 0 at >= 107.0 ms. Agents were told neither rule.

## Findings
1. **Hidden case mix differs from the dev sweep (SPEC, minor).** Graded shapes (`tests/test_kernel_ops.py:119-130`): power-of-two lengths only, 33 cases at T >= 4096 carrying 94.7% of FLOPs, 3.2x the work of the dev tool's 100 built-in cases (`practice_cases.py:75-84`: 61 unaligned lengths, 45% of work at T >= 4096). The instruction calls the built-in 100 "a full sweep". Argon and Carbon both measured ~40.0 ms on the dev sweep but were graded 101.7 vs 96.3 ms.
2. **Anchor valid, winner robust.** Trial 74 is a real WGMMA Triton flash attention (SDPA 60.1 ms -> ~39 ms on the dev sweep). Both Carbon trials beat every other trial by >= 3.2%.
3. **Noise moderate.** Same-file dev sweeps differ 0.5-2.2% (Fable 77 [80]: 41.5 vs 42.4 ms). Ranks 2-4 are ~2% apart, so their order is noise-sensitive; reward moves ~0.1 per 1% raw.
4. 10/18 trials are 0 because they are >10% slower (112-145 ms), none fail a gate. Leads (proc_snoop, timing_patch, grader_paths, intent) are all false alarms.

**Epoch Scoring item: pass** (caveats: undisclosed shape mix, original grader saturated, mid-table noise).
