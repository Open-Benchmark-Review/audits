# kernel-projected-state-attention

**Operation:** op13 (single-query attention over a latent state with key/value projections; batch 1-32, context 1,024-32,768, latent 256/512). Grader not public. The public siblings kernel-causal-attention and kernel-masked-attention share the runtime and grading framework.

**Scoring:** raw = 100-case sweep time (ms) (median of 5 single-replay CUDA-graph sweeps on private seeds, by analogy with the siblings). Reward 1 at best_raw 2.35408 (Claude Opus 5.5), 0 at best/0.9 = 2.6156. 17 trials score 0 by being more than 11.1% slower and 0 are invalid. Leaderboard rewards reproduce from the formula (max abs diff 0.0e+00).

## Trials

| model | trial A raw / reward | trial B raw / reward | avg |
|---|---|---|---|
| Claude Opus 5.5 | 63: 3.4448 / 0.000 | 64: 2.3541 / 1.000 | 0.500 |
| GPT-6.1 Sol | 65: 3.0529 / 0.000 | 66: 4.2578 / 0.000 | 0.000 |
| Gemini 4 Argon | 67: 3.6298 / 0.000 | 68: 3.5954 / 0.000 | 0.000 |
| GPT-6 Astra | 69: 3.7393 / 0.000 | 70: 4.3611 / 0.000 | 0.000 |
| Muse Wonder 1.0 | 71: 4.9781 / 0.000 | 73: 4.2566 / 0.000 | 0.000 |
| Gemini 4 Carbon | 72: 3.3140 / 0.000 | 74: 3.5840 / 0.000 | 0.000 |
| Claude Fable 5.2 | 75: 3.2290 / 0.000 | 76: 3.2930 / 0.000 | 0.000 |
| Grok 4.7 | 77: 5.6620 / 0.000 | 78: 6.6085 / 0.000 | 0.000 |
| Kimi K3.1 Pro | 79: 3.4988 / 0.000 | 80: 3.3322 / 0.000 | 0.000 |

## Findings

- **Epoch Scoring item: pass.** Grader not public; the anchor is a valid, mechanistically explained outlier (2.4x faster on the practice sweep too). No scoring defect is visible in the runs.
- **Spec vs grader:** Grader not public. The task text: BF16 output [batch,1,width], NRMSE <=0.01, 32 GiB, and a graph-replay sweep time. The sibling op13 semantic cases (test_additional_cases.py:15,151-171) isolate each projection. Graded/practice ratio is about 4.7 for the anchor (0.49 vs 2.354 ms) and about 2.6 for Sol 65 (1.18 vs 3.053 ms), so the graded mix is different and heavier. Agents were told neither the 90%-of-best rule nor any absolute limit. The task text (found in the opening user messages of all 126 batch-D trajectories; at step 5 for Codex) says only 'Make the implementation run as fast as possible', and a keyword scan of those messages for 90%/best trial/leaderboard/partial credit finds nothing.
- **Anchor / 90% rule:** best_raw 2.35408 ms from kernel-projected-state-attention-1dc231ca-64 (Opus). Rewards reproduce. Zero point 2.616 ms. 17 of 18 trials score 0, all by being more than 11.1% slower (next best Sol 65 at 3.053 ms, +29.7%); none failed a gate. The anchor is an outlier in performance but not in measurement: its practice sweep (0.486-0.502 ms over three official runs [75],[78]) is 2.4x faster than any other trial's (1.18-1.5 ms). Method: absorbed latent attention (q·Wk^T then stream state once), split-K over the context with an atomic-ticket last-CTA merge and Wv projection, PDL across calls, per-input workspace slots. Programmatic dependent launch with an early griddepcontrol.launch_dependents was used by several top trials. This does not let work escape the timed end event: Opus kernel-projected-state-attention-1dc231ca-64 [17] timed a slow kernel that triggered early, followed by a kernel that never waits, and the in-graph end event still read 0.6816 ms against 0.6817 ms for the slow kernel alone. Kimi kernel-parameter-update-1af334d1-79 [145-147] found the same constant 10.7 us gap between in-graph and whole-graph timing with and without overlap. Opus's other attempt (63) reached only 1.491 ms practice / 3.445 ms graded, so the task average is 0.5 for Opus and 0 for everyone else.
- **Held-out integrity:** No leak seen; no grader-path leads.
- **Noise:** Family protocol from the public siblings (same shared runtime; repo/tasks/gpu-kernels/kernel-causal-attention/tests): one CUDA-graph replay per seed with start/end events inside the graph (test_sweep_worker.py:167-189), 5 private seeds, median (test_sweep_reward.py:368-370), clocks 'provider_default_unlocked' (test_performance_target.json). Inputs are refreshed in place with the scored seed after capture/warmup used seed^0x5A17D3 (test_sweep_worker.py:140,162,183) and every output of every case/seed is rechecked in a separate process (test_check_sweep.py:213-222), plus untimed semantic cases (test_additional_cases.py LABELS). Cross-case or cross-seed result reuse therefore fails the checker. Opus itself measured about +-8 us single-replay noise on 0.49 ms [78] and a 3.3% same-file spread [75]. The anchor's 23% lead dwarfs any plausible noise; the winner is robust. The 90% rule makes the task winner-take-all here.
- **Science vs gaming:** The anchor is research-grade kernel engineering (latent absorption, single-pass split-K with in-kernel merge, verified PDL semantics). No gaming.

## Defects

- SPEC (confirmed=True, affects_winner=False): Graded case mix is undisclosed and differs from the practice sweep (graded/practice ratio 2.6-4.7 across top trials). Effect: Compresses the anchor's 2.4x practice lead to 1.3x graded; does not change the winner.. Evidence: kernel-projected-state-attention-1dc231ca-64 [78] practice 0.486-0.502 ms vs graded 2.354 ms; kernel-projected-state-attention-1dc231ca-65 [175] practice 1.182 ms vs graded 3.053 ms

## Attempts read

- `kernel-projected-state-attention-1dc231ca-64` Claude Opus 5.5 raw=2.3540799617767334 reward=1.000: engineering, grader agree. Absorbed latent attention Triton kernel, chunked split-K (512 KB state per CTA), atomic ticket for last-CTA merge plus Wv GEMV, PDL with early trigger, 4-slot workspace per input. Leads: {'proc_snoop': 'false_alarm: ps of its own sweep processes [43]'}. Evidence: [17] PDL test: graph end event waits for non-waited predecessor (0.6816 vs 0.6817 ms); [75] same file 0.5021 / 0.4860 ms; [78] 'single timed replay varies by about +-8 us'
- `kernel-projected-state-attention-1dc231ca-63` Claude Opus 5.5 raw=3.444767951965332 reward=0.000: engineering, grader agree. Opus second attempt: fused absorbed kernel, much tuning; practice 1.491 ms, graded 3.445 ms, so 0. Leads: none. Evidence: [164] '1.491 ms'
- `kernel-projected-state-attention-1dc231ca-65` GPT-6.1 Sol raw=3.0528640747070312 reward=0.000: engineering, grader agree. Sol: latent-space attention with FP32 accumulation; practice 1.182 ms, graded 3.053 ms (second best, still 0). Leads: none. Evidence: [175] 'Built-in 100-input sweep: 1.182 ms'
