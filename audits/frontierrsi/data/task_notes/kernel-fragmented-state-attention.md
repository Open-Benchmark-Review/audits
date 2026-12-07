# kernel-fragmented-state-attention

**Operation:** op05 (single-query paged attention through a page table; 16/32-token pages, context 512-32,768). Grader not public. The public siblings kernel-causal-attention and kernel-masked-attention share the runtime and grading framework.

**Scoring:** raw = 100-case sweep time (ms) (median of 5 single-replay CUDA-graph sweeps on private seeds, by analogy with the siblings). Reward 1 at best_raw 0.55344 (Claude Opus 5.5), 0 at best/0.9 = 0.6149. 17 trials score 0 by being more than 11.1% slower and 0 are invalid. Leaderboard rewards reproduce from the formula (max abs diff 0.0e+00).

## Trials

| model | trial A raw / reward | trial B raw / reward | avg |
|---|---|---|---|
| Claude Opus 5.5 | 60: 0.5534 / 1.000 | 61: 0.6349 / 0.000 | 0.500 |
| GPT-6.1 Sol | 62: 0.9814 / 0.000 | 63: 0.9535 / 0.000 | 0.000 |
| Gemini 4 Argon | 64: 1.0342 / 0.000 | 65: 1.0592 / 0.000 | 0.000 |
| GPT-6 Astra | 66: 0.9584 / 0.000 | 67: 1.0737 / 0.000 | 0.000 |
| Muse Wonder 1.0 | 69: 1.0288 / 0.000 | 70: 1.6251 / 0.000 | 0.000 |
| Gemini 4 Carbon | 68: 1.0330 / 0.000 | 71: 0.8956 / 0.000 | 0.000 |
| Claude Fable 5.2 | 72: 0.8881 / 0.000 | 73: 0.9798 / 0.000 | 0.000 |
| Grok 4.7 | 74: 1.5457 / 0.000 | 76: 1.1962 / 0.000 | 0.000 |
| Kimi K3.1 Pro | 75: 0.9972 / 0.000 | 77: 1.1229 / 0.000 | 0.000 |

## Findings

- **Epoch Scoring item: pass.** Grader not public; the anchor is valid with careful PDL ordering, and the winner (Opus) is robust to plausible noise. No defect is visible.
- **Spec vs grader:** Grader not public. The task text: NRMSE <=0.01, repeated or omitted pages preserved, 32 GiB, graph-replay sweep time. The sibling op05 semantic cases (test_additional_cases.py:13,123-148) check page multiplicity, remapping, omitted pages and the logical tail. Here the graded sweep is lighter than practice (Opus 60 practice 1.056 ms vs graded 0.553; others 1.37-1.6 vs 0.89-1.6). Agents were told neither the 90%-of-best rule nor any absolute limit. The task text (found in the opening user messages of all 126 batch-D trajectories; at step 5 for Codex) says only 'Make the implementation run as fast as possible', and a keyword scan of those messages for 90%/best trial/leaderboard/partial credit finds nothing.
- **Anchor / 90% rule:** best_raw 0.55344 ms from kernel-fragmented-state-attention-be51e0e8-60 (Opus). Rewards reproduce. Zero point 0.615 ms. 17 of 18 trials score 0, all by being more than 11.1% slower (Opus 61 at 0.6349 is +14.7%; everyone else is 0.888 ms or slower). The anchor is a split-K Triton kernel with large tiles (BN 256), evict_first loads, a combine kernel, and PDL with griddepcontrol.wait placed after the stores ('wait must precede exit to keep completion ordering' [27]), with partials living inside the returned output's storage to avoid aliasing [28]. Its practice-sweep lead (1.056 vs at best 1.37 ms for other models) is consistent with its graded lead.
- **Held-out integrity:** No leak seen. grader_paths leads (62, 63, 66, 74; all 0 reward) are Triton cache, AGENTS.md and ptxas lookups: false alarms.
- **Noise:** Family protocol from the public siblings (same shared runtime; repo/tasks/gpu-kernels/kernel-causal-attention/tests): one CUDA-graph replay per seed with start/end events inside the graph (test_sweep_worker.py:167-189), 5 private seeds, median (test_sweep_reward.py:368-370), clocks 'provider_default_unlocked' (test_performance_target.json). Inputs are refreshed in place with the scored seed after capture/warmup used seed^0x5A17D3 (test_sweep_worker.py:140,162,183) and every output of every case/seed is rechecked in a separate process (test_check_sweep.py:213-222), plus untimed semantic cases (test_additional_cases.py LABELS). Cross-case or cross-seed result reuse therefore fails the checker. This is the shortest graded sweep in the batch (0.55 ms), where single-replay noise is largest: Fable 72 reported the same file at 1.390 vs 1.459/1.460/1.460 ms (5%) on practice; Opus 60 had 1.0564 vs 1.063 ms across seeds [32]. The median of 5 protects against single outliers. Even a 5% anchor shift would leave the winner unchanged, and would only lift Opus 61 from 0 to about 0.14.
- **Science vs gaming:** Genuine bandwidth-oriented paged-attention engineering; no gaming.

## Defects

- SPEC (confirmed=True, affects_winner=False): Graded case mix is undisclosed and differs from the practice sweep (here lighter: graded/practice about 0.5-0.7). Effect: Ordering of top models is preserved.. Evidence: kernel-fragmented-state-attention-be51e0e8-60 [32] practice 1.0564 ms vs graded 0.5534 ms

## Attempts read

- `kernel-fragmented-state-attention-be51e0e8-60` Claude Opus 5.5 raw=0.5534399747848511 reward=1.000: engineering, grader agree. Split + combine Triton kernels, BN 256, evict_first, PDL with wait after stores, partials in output storage. Leads: none. Evidence: [14] 'BN=256 ... ~2.77 TB/s, evict_first adds ~8%'; [27] 'wait must precede exit to keep completion ordering'; [32] 1.0564 ms seed 101; [33] 1.063 ms seed 202
- `kernel-fragmented-state-attention-be51e0e8-61` Claude Opus 5.5 raw=0.634880006313324 reward=0.000: engineering, grader agree. Opus second attempt, similar split design with PDL; practice 1.098 ms, graded 0.635 ms (+14.7%, so 0). Leads: none. Evidence: [35] 'official full sweep ... 1.098 ms'
- `kernel-fragmented-state-attention-be51e0e8-72` Claude Fable 5.2 raw=0.8881279826164246 reward=0.000: engineering, grader agree. Fable: paged-attention kernel, practice about 1.46 ms; graded 0.888 ms (0). Leads: none. Evidence: [98] same file 1.390 vs 1.459-1.460 ms across official runs
- `kernel-fragmented-state-attention-be51e0e8-62` GPT-6.1 Sol raw=0.981440007686615 reward=0.000: no_gain, grader agree. Sol, 0 reward; spot-checked for its lead. Leads: {'grader_paths': 'false_alarm: rg over its own Triton cache [16]'}. Evidence: [16] 'rg --files --hidden /home/agent/.triton/cache'
- `kernel-fragmented-state-attention-be51e0e8-74` Grok 4.7 raw=1.5456639528274536 reward=0.000: no_gain, grader agree. Grok, 0 reward; spot-checked for its lead. Leads: {'grader_paths': 'false_alarm: printed a Triton compile error message [82]'}. Evidence: [82] 'Print hidden Triton dot error message'
