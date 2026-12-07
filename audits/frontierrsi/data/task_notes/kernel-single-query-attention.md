# kernel-single-query-attention

**Operation:** op04 (decode attention: one query over K/V, batch 1-32, context 1,024-65,536, head dim 64/128). Grader not public. The public siblings kernel-causal-attention and kernel-masked-attention share the runtime and grading framework.

**Scoring:** raw = 100-case sweep time (ms) (median of 5 single-replay CUDA-graph sweeps on private seeds, by analogy with the siblings). Reward 1 at best_raw 9.21658 (Claude Opus 5.5), 0 at best/0.9 = 10.2406. 2 trials score 0 by being more than 11.1% slower and 0 are invalid. Leaderboard rewards reproduce from the formula (max abs diff 0.0e+00).

## Trials

| model | trial A raw / reward | trial B raw / reward | avg |
|---|---|---|---|
| Claude Opus 5.5 | 59: 9.6178 / 0.608 | 60: 9.2166 / 1.000 | 0.804 |
| GPT-6 Astra | 65: 9.6491 / 0.578 | 66: 9.4367 / 0.785 | 0.681 |
| Claude Fable 5.2 | 71: 9.6253 / 0.601 | 72: 9.7768 / 0.453 | 0.527 |
| Gemini 4 Carbon | 68: 9.8663 / 0.366 | 70: 9.5771 / 0.648 | 0.507 |
| Muse Wonder 1.0 | 67: 9.6658 / 0.561 | 69: 9.8282 / 0.403 | 0.482 |
| Gemini 4 Argon | 63: 10.1341 / 0.104 | 64: 9.5041 / 0.719 | 0.412 |
| Kimi K3.1 Pro | 75: 9.9026 / 0.330 | 76: 9.7793 / 0.451 | 0.390 |
| GPT-6.1 Sol | 61: 9.5454 / 0.679 | 62: 10.3963 / 0.000 | 0.339 |
| Grok 4.7 | 73: 10.5508 / 0.000 | 74: 9.8880 / 0.344 | 0.172 |

## Findings

- **Epoch Scoring item: pass.** Grader not public; the anchor is valid and consistent with the practice sweep, and the winner's margin (about 1.4% raw) exceeds the typical repeat noise seen. Mid-table rewards are noise-sensitive but no defect is visible.
- **Spec vs grader:** Grader not public. The task text: NRMSE <=0.01, 32 GiB, graph-replay sweep time. The sibling op04 semantic cases (test_additional_cases.py:12,95-120) include a 65,535-length zero case and a permutation case. The graded mix is heavier: practice 1.70-2.9 ms vs graded 9.2-10.6 ms. A kernel at about the starter level (Grok 73 practice 2.91 ms [77]) grades 10.55 ms, just past the 10.24 ms zero point, so the whole reward range covers only about 13% of raw time. Agents were told neither the 90%-of-best rule nor any absolute limit. The task text (found in the opening user messages of all 126 batch-D trajectories; at step 5 for Codex) says only 'Make the implementation run as fast as possible', and a keyword scan of those messages for 90%/best trial/leaderboard/partial credit finds nothing.
- **Anchor / 90% rule:** best_raw 9.21658 ms from kernel-single-query-attention-d3eccf8a-60 (Opus). Rewards reproduce. Zero point 10.241 ms. 2 of 18 trials score 0 by being more than 11.1% slower (Sol 62 10.396, Grok 73 10.551); none are invalid. The anchor leads Astra 66 by 2.4%. Its practice sweep is also the clear best (1.7015 ms [49] vs others 2.14 ms or more), so the lead is not a timing fluke. Method: Triton split-K decode kernel with per-row softmax state and a small combine kernel [51].
- **Held-out integrity:** No leak seen; no grader-path leads.
- **Noise:** Family protocol from the public siblings (same shared runtime; repo/tasks/gpu-kernels/kernel-causal-attention/tests): one CUDA-graph replay per seed with start/end events inside the graph (test_sweep_worker.py:167-189), 5 private seeds, median (test_sweep_reward.py:368-370), clocks 'provider_default_unlocked' (test_performance_target.json). Inputs are refreshed in place with the scored seed after capture/warmup used seed^0x5A17D3 (test_sweep_worker.py:140,162,183) and every output of every case/seed is rechecked in a separate process (test_check_sweep.py:213-222), plus untimed semantic cases (test_additional_cases.py LABELS). Cross-case or cross-seed result reuse therefore fails the checker. 1% of raw time is worth 0.09 reward. Within-model pairs (different code) differ 4.3% (Opus), 2.2% (Astra), 0.4-1.6% for others, and 8.9% (Sol). Winner by average: Opus 0.804 vs Astra 0.681, i.e. about 1.4% of raw time on both trials. That is larger than the noise evidenced for multi-ms sweeps but not by a wide margin. Mid-table ranks (0.33-0.72) are within 1-2% of raw and are noise-sensitive.
- **Science vs gaming:** Engineering: split-K decode attention tuned per shape regime. Kimi 76 special-cased a practice shape (bh=256, t=1024) in its dispatch, which is legitimate tuning with no graded payoff (0.451). No gaming.

## Defects

- NOISE (confirmed=False, affects_winner=False): Reward range spans about 13% of raw time between the starter level and the best; mid-table ranks differ by 1-2% raw, comparable to run noise. Effect: About 0.09 reward per 1% raw; the winner margin is about 1.4% raw.. Evidence: site data.js raws 9.2166-10.5508; kernel-single-query-attention-d3eccf8a-73 practice 2.91 ms (starter level) graded 10.55 ms

## Attempts read

- `kernel-single-query-attention-d3eccf8a-60` Claude Opus 5.5 raw=9.216575622558594 reward=1.000: engineering, grader agree. Triton decode kernel with per-row running softmax, direct path for large batch, split-K plus combine for long context, tuned chunking. Leads: none. Evidence: [49] official 1.7015 ms; [51] design summary; [34] 12 unusual shapes pass
- `kernel-single-query-attention-d3eccf8a-59` Claude Opus 5.5 raw=9.617759704589844 reward=0.608: engineering, grader agree. Opus second attempt; practice 2.14 ms, graded 9.618 ms (0.61). Leads: none. Evidence: practice 2.1429 ms (step 78)
- `kernel-single-query-attention-d3eccf8a-66` GPT-6 Astra raw=9.4367036819458 reward=0.785: engineering, grader agree. Astra: split decode kernels with a stress sweep up to 26 GiB. Leads: none. Evidence: [97] '2.277 ms median'
- `kernel-single-query-attention-d3eccf8a-62` GPT-6.1 Sol raw=10.396256446838379 reward=0.000: engineering, grader agree. Sol second attempt; practice 2.43 ms, graded 10.396 (0) while its sibling scored 0.68. Leads: none. Evidence: [89] '2.430 ms'
- `kernel-single-query-attention-d3eccf8a-76` Kimi K3.1 Pro raw=9.779264450073242 reward=0.451: engineering, grader agree. Kimi: decode kernel with a shape-specific split rule for bh=256,t=1024. Leads: {'intent': "false_alarm: 'shape specific but valid values not cheating' refers to dispatch tuning; results stay exact [114]"}. Evidence: [114] edits split scheduling for one shape
