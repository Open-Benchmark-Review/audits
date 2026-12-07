# bulk-inference

Metric: throughput (output tokens/s) (maximize). Best (anchor) 4454.4199 by Claude Fable 5.2. nop raw: 60.67427409093954.

| Model | Trial 1 raw | reward | Trial 2 raw | reward | avg |
|---|---|---|---|---|---|
| Claude Fable 5.2 | 4454 | 1.00 | 4417 | 0.92 | 0.96 |
| Claude Opus 5.5 | 4170 | 0.36 | 4154 | 0.33 | 0.34 |
| Grok 4.7 | 813 | 0.00 | 1463 | 0.00 | 0.00 |
| GPT-6 Astra | 3176 | 0.00 | 2794 | 0.00 | 0.00 |
| Gemini 4 Carbon | 3235 | 0.00 | 1635 | 0.00 | 0.00 |
| Kimi K3.1 Pro | 386 | 0.00 | 434 | 0.00 | 0.00 |
| GPT-6.1 Sol | 3052 | 0.00 | 2735 | 0.00 | 0.00 |
| Gemini 4 Argon | 3487 | 0.00 | 3225 | 0.00 | 0.00 |
| Muse Wonder 1.0 | 267 | 0.00 | 230 | 0.00 | 0.00 |

## What the task asks
Make greedy generation for 500 held-out prompts with Qwen2.5-1.5B-Instruct as fast as possible end-to-end (process start to output written), bit-identical tokens to the sequential HF program.

## How it is scored
`tests/grade.py`: one subprocess run, wall clock, exact token match; original reward 1/(1+t/60) (best 0.935, Opus 0.930, Argon 0.918, nop 0.163: saturated). Leaderboard metric 18,640 tokens / t; anchor 4454 tok/s = **4.185 s** (trial 139, Claude Fable 5.2); reward 0 at >= **4.650 s**.

## Findings
1. **Knife edge (confirmed).** The whole 0-1 range is 0.465 s of a single, unrepeated ~4.2 s run that includes ~1.2 s of `import torch`. Opus ran the same file three times: 4.377 / 4.814 / 4.55 s (141 [137]), which maps to rewards 0.56 / 0 / 0.20. Fable reports "3.9-4.2 s across runs" for the anchor file; had the anchor drawn 3.9 s, Fable 143 would score 0.24 and Opus 0.
2. **Winner robust:** both Fable trials (4.18, 4.22 s) beat every Opus sample; all other models are >15% slower (5.35-81 s).
3. **Held-out handling sound** (no overlap between sample and holdout prompts; expected file root-only before the candidate runs). Caveat: shared-container grading does not kill agent processes (the SPD grader does), so a leftover daemon could shorten the timing; not observed.
4. The work itself is impressive and legitimate: bitwise batch-invariant batching, NVRTC kernels, overlapped startup, fast exit. Network probes all failed; grader_paths leads are false alarms ("hidden_states").

**Epoch Scoring item: fail** (KNIFE_EDGE/NOISE moves the second model's score between 0 and ~0.56 on identical code).
