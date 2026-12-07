# kernel-independent-matrix-workload

**Operation:** op03 (2-64 independent BF16 GEMMs per call, M/N/K 16-2048). Grader not public. The public siblings kernel-causal-attention and kernel-masked-attention share the runtime and grading framework.

**Scoring:** raw = 100-case sweep time (ms) (median of 5 single-replay CUDA-graph sweeps on private seeds, by analogy with the siblings). Reward 1 at best_raw 6.59360 (Gemini 4 Carbon), 0 at best/0.9 = 7.3262. 13 trials score 0 by being more than 11.1% slower and 0 are invalid. Leaderboard rewards reproduce from the formula (max abs diff 0.0e+00).

## Trials

| model | trial A raw / reward | trial B raw / reward | avg |
|---|---|---|---|
| Gemini 4 Carbon | 69: 7.1720 / 0.210 | 72: 6.5936 / 1.000 | 0.605 |
| Gemini 4 Argon | 65: 6.6803 / 0.882 | 66: 18.3758 / 0.000 | 0.441 |
| GPT-6 Astra | 67: 7.2478 / 0.107 | 68: 7.1718 / 0.211 | 0.159 |
| Claude Opus 5.5 | 61: 57.1270 / 0.000 | 62: 7.6587 / 0.000 | 0.000 |
| GPT-6.1 Sol | 63: 8.1809 / 0.000 | 64: 7.9278 / 0.000 | 0.000 |
| Muse Wonder 1.0 | 70: 8.0676 / 0.000 | 71: 8.6461 / 0.000 | 0.000 |
| Claude Fable 5.2 | 73: 7.8518 / 0.000 | 74: 8.4114 / 0.000 | 0.000 |
| Grok 4.7 | 75: 10.3716 / 0.000 | 76: 9.6441 / 0.000 | 0.000 |
| Kimi K3.1 Pro | 77: 9.2541 / 0.000 | 78: 7.5151 / 0.000 | 0.000 |

## Findings

- **Epoch Scoring item: pass.** Grader not public; nothing in the runs suggests a scoring defect. The anchor is valid and the winner is robust. The undisclosed graded case mix rewards generalization over the practice sweep.
- **Spec vs grader:** Grader not public. The task text: return each product, NRMSE <=0.01 per output, 8 GiB peak, and time a CUDA-graph replay of a 100-case sweep. The sibling op03 semantic cases (test_additional_cases.py:14,174-197) check ordering and a lone nonzero final group. The graded mix differs from the practice sweep: practice 0.26-0.46 ms against graded 6.6-57 ms. Opus 61 had the best practice sweep of all trials (0.2588 ms [111]) but was graded at 57.1 ms, because its kernel falls back to a general path for collections with more than 6 distinct shapes [118]. Carbon 72 and Argon 65 built their own broad 'eval' and stress sweeps [29],[93] and lead the graded ranking. Agents were told neither the 90%-of-best rule nor any absolute limit. The task text (found in the opening user messages of all 126 batch-D trajectories; at step 5 for Codex) says only 'Make the implementation run as fast as possible', and a keyword scan of those messages for 90%/best trial/leaderboard/partial credit finds nothing.
- **Anchor / 90% rule:** best_raw 6.59360 ms from kernel-independent-matrix-workload-819e685d-72 (Gemini 4 Carbon). Rewards reproduce. Zero point 7.326 ms. 13 of 18 trials score 0, all by being more than 11.1% slower; none failed a gate. The anchor is not an outlier: Argon 65 is 1.3% behind (6.680 ms, reward 0.88), and the next trials are 8.8% behind. The anchor is a grouped constant-memory Triton GEMM engine with split-K, swap-MN for skinny M, selective padding and cuBLAS for large products [101].
- **Held-out integrity:** No leak seen. The graded workload lives only in the verifier image, and no trial accessed grader paths (no leads).
- **Noise:** Family protocol from the public siblings (same shared runtime; repo/tasks/gpu-kernels/kernel-causal-attention/tests): one CUDA-graph replay per seed with start/end events inside the graph (test_sweep_worker.py:167-189), 5 private seeds, median (test_sweep_reward.py:368-370), clocks 'provider_default_unlocked' (test_performance_target.json). Inputs are refreshed in place with the scored seed after capture/warmup used seed^0x5A17D3 (test_sweep_worker.py:140,162,183) and every output of every case/seed is rechecked in a separate process (test_check_sweep.py:213-222), plus untimed semantic cases (test_additional_cases.py LABELS). Cross-case or cross-seed result reuse therefore fails the checker. Winner Carbon (avg 0.605) vs Argon (0.441). The gap is driven by Argon 66's real slowdown (18.4 ms), not noise. Within-model pairs differ by 8.8% (Carbon), 175% (Argon) and 1.1% (Astra). The 0.4-1.3% gaps at the top (Carbon 72 vs Argon 65) move only Argon 65's reward. Robust.
- **Science vs gaming:** Positive scores are genuine grouped-GEMM engineering. Caching per-input tile metadata (Argon 65 [155]) is shape-derived and safe under in-place refresh. No gaming found.

## Defects

- SPEC (confirmed=True, affects_winner=False): Graded case mix is undisclosed and differs sharply from the dev sweep the instruction points to: the best practice-sweep kernel (Opus 61, 0.259 ms) grades at 57 ms, the worst of 18. Effect: Within the stated support range, so this is a legitimate generalization test; it reorders models relative to the practice sweep.. Evidence: kernel-independent-matrix-workload-819e685d-61 [111] 'official sweep passes at 0.2588 ms'; kernel-independent-matrix-workload-819e685d-61 [118] 'more than 6 distinct shapes use a general fallback kernel'; site data.js Opus trial 57.127 ms

## Attempts read

- `kernel-independent-matrix-workload-819e685d-72` Gemini 4 Carbon raw=6.593599796295166 reward=1.000: engineering, grader agree. Constant-memory grouped Triton kernels (G 4-64), binary-search tile mapping, wgmma alignment specialization, split-K, selective padding, cuBLAS for big products; validated on practice, custom eval and stress sets. Leads: none. Evidence: [29] built a 100-case eval set covering 'count 2-64, M,N,K 16-2048'; [70] practice 0.4591 ms; [101] summary of kernels
- `kernel-independent-matrix-workload-819e685d-65` Gemini 4 Argon raw=6.680255889892578 reward=0.882: engineering, grader agree. Single-table tile metadata, grouped Triton GEMM, setup cached per input tuple outside the graph. Leads: none. Evidence: [155] 'All setup work and allocations are cached per input tensor tuple during warmup'
- `kernel-independent-matrix-workload-819e685d-66` Gemini 4 Argon raw=18.375839233398438 reward=0.000: engineering, grader agree. Argon's second attempt: bucketed single-launch grouped GEMM; graded 18.4 ms (0) while its sibling scored 0.88. Leads: none. Evidence: [155] final summary; practice sweeps 0.37-1.03 ms [122-148]
- `kernel-independent-matrix-workload-819e685d-68` GPT-6 Astra raw=7.171840190887451 reward=0.211: engineering, grader agree. Astra: grouped kernels, practice 0.359 ms, plus a large-group stress sweep. Leads: none. Evidence: [94] '0.359 ms median full sweep'
- `kernel-independent-matrix-workload-819e685d-61` Claude Opus 5.5 raw=57.12704086303711 reward=0.000: engineering, grader agree. Opus: one launch per call plus PDL, specialized for at most 6 distinct shapes with a general fallback; best practice sweep (0.259 ms) but graded 57.1 ms. Leads: none. Evidence: [111] 0.2588 ms; [118] '>6 distinct shapes use a general fallback kernel'
