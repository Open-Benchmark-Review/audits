# kernel-masked-attention

Metric: 100-case sweep time (ms) (minimize). Best (anchor) 51.0238 by Gemini 4 Carbon. nop raw: None.

| Model | Trial 1 raw | reward | Trial 2 raw | reward | avg |
|---|---|---|---|---|---|
| Gemini 4 Carbon | 51.33 | 0.95 | 51.02 | 1.00 | 0.97 |
| Claude Fable 5.2 | 53.58 | 0.55 | 52.68 | 0.71 | 0.63 |
| Claude Opus 5.5 | 54.53 | 0.38 | 52.73 | 0.70 | 0.54 |
| Gemini 4 Argon | 52.58 | 0.73 | - | 0.00 | 0.36 |
| GPT-6.1 Sol | 56.22 | 0.08 | 53.44 | 0.57 | 0.33 |
| GPT-6 Astra | 54.42 | 0.40 | 57.38 | 0.00 | 0.20 |
| Muse Wonder 1.0 | 62.50 | 0.00 | 79.86 | 0.00 | 0.00 |
| Grok 4.7 | 94.52 | 0.00 | 198.15 | 0.00 | 0.00 |
| Kimi K3.1 Pro | - | 0.00 | 61.09 | 0.00 | 0.00 |

## What the task asks
Block-masked attention (64/128 mask blocks, 10-40% density, diagonal always on) forward + backward, BF16, NRMSE <= 0.01, 32 GiB; the mask is a dense [T,T] Boolean, block width not given.

## How it is scored
Same harness as the causal task (median of 5 single CUDA-graph replays, independent checker) plus 4 untimed structured cases with partial final blocks and 6 semantic cases. Original grader: 1.0 at <= 154.1 ms (15 of 18 trials would get 1.0). Leaderboard anchor 51.02 ms (trial 70, Gemini 4 Carbon); 0 at >= 56.69 ms.

## Findings
1. **Batch/head distribution never stated (SPEC).** The instruction gives ranges only for length, block width and density. The 100 dev cases are all batch 1, 8 heads; the graded sweep (`tests/test_kernel_ops.py:64-77`) has batch 1-4 in 59 cases and 16 heads x head_dim 128 in 50.
2. **Two unexplained invalid trials.** Argon 64 and Kimi 73 passed the 100 dev cases (Kimi at two seeds) yet have no raw. Neither trajectory ever tested batch > 1 or 16 heads. Kimi's late, fragile T=257 tail fix makes a genuine failure plausible; Argon 64's cause cannot be determined without verifier logs (if it was a false negative, Argon's average would go 0.36 -> ~0.7).
3. **Tight cluster vs noise.** Six models have a trial within 7% of the best; places 2-6 are ~1-2% apart. Same-file dev spread 1.4% (Fable 72), and Argon measured a 4.7% SM-clock step between sweeps (64 [217]). Shifting Opus by -1.5% swaps 2nd and 3rd.
4. Anchor valid (Carbon's other trial 51.33 ms); winner robust. 6 trials 0 by window, 2 by gate.

**Epoch Scoring item: unclear.**
