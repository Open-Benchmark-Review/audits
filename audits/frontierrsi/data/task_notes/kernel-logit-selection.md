# kernel-logit-selection

**Operation:** op16 (top-k/top-p sampling: FP32 renormalized probabilities plus int64 samples from supplied uniforms; batch 1-256, vocab 16 or 8,192-131,072, k 1-100, p 0.8-1.0). Grader not public. The public siblings kernel-causal-attention and kernel-masked-attention share the runtime and grading framework.

**Scoring:** raw = 100-case sweep time (ms) (median of 5 single-replay CUDA-graph sweeps on private seeds, by analogy with the siblings). Reward 1 at best_raw 1.94598 (Gemini 4 Carbon), 0 at best/0.9 = 2.1622. 14 trials score 0 by being more than 11.1% slower and 3 are invalid. Leaderboard rewards reproduce from the formula (max abs diff 0.0e+00).

## Trials

| model | trial A raw / reward | trial B raw / reward | avg |
|---|---|---|---|
| Gemini 4 Carbon | 67: 3.8869 / 0.000 | 69: 1.9460 / 1.000 | 0.500 |
| Claude Opus 5.5 | 59: 4.6284 / 0.000 | 60: 3.4001 / 0.000 | 0.000 |
| GPT-6.1 Sol | 61: 5.9911 / 0.000 | 62: 4.3561 / 0.000 | 0.000 |
| Gemini 4 Argon | 63: invalid / 0.000 | 64: invalid / 0.000 | 0.000 |
| GPT-6 Astra | 65: 3.4039 / 0.000 | 66: 3.9225 / 0.000 | 0.000 |
| Muse Wonder 1.0 | 68: 7.3847 / 0.000 | 70: 23.3254 / 0.000 | 0.000 |
| Claude Fable 5.2 | 71: 2.6431 / 0.000 | 72: 3.4586 / 0.000 | 0.000 |
| Grok 4.7 | 74: 8.3993 / 0.000 | 75: invalid / 0.000 | 0.000 |
| Kimi K3.1 Pro | 73: 11.2177 / 0.000 | 76: 13.0098 / 0.000 | 0.000 |

## Findings

- **Epoch Scoring item: pass.** Grader not public; the anchor is valid and robust. Three invalid trials cannot be checked without verifier reports. For Argon 64 (practice speed equal to the anchor's) the final code rounds the 16-token CDF up to FP32 before comparing uniforms. That plausibly violates the stated 1e-10 boundary rule, so the invalidation is likely legitimate.
- **Spec vs grader:** Grader not public. The task text specifies exact semantics: stable ordering, a 1e-6 band around p, a contiguous nonempty retained prefix, probability NRMSE <=1e-4, samples that agree with the returned CDF to a 1e-10 boundary, and TV <=0.01 for 16-token cases. The sibling op16 semantic cases (test_additional_cases.py:18,262-284) probe p = 0.875 +- 4e-6 (outside the 1e-6 band), uniforms at CDF boundaries +- 2e-9 (above the 1e-10 tolerance), and k=100 > V=16 with 1M uniforms. These match the instruction's rules. Graded/practice ratio differs a lot by trial: Carbon 69 0.577 -> 1.946 (3.4x), Astra 66 0.590 -> 3.92 (6.6x), Fable 71 0.834 -> 2.643. Carbon explicitly stress-tested B=256, V=131072 [47]. Agents were told neither the 90%-of-best rule nor any absolute limit. The task text (found in the opening user messages of all 126 batch-D trajectories; at step 5 for Codex) says only 'Make the implementation run as fast as possible', and a keyword scan of those messages for 90%/best trial/leaderboard/partial credit finds nothing.
- **Anchor / 90% rule:** best_raw 1.94598 ms from kernel-logit-selection-73e8d9d0-69 (Gemini 4 Carbon). Rewards reproduce. Zero point 2.162 ms. 17 of 18 trials score 0: 14 by being more than 11.1% slower (next Fable 71 at 2.643, +35.8%) and 3 invalid (Argon 63, Argon 64, Grok 75; no raw). The anchor is a 'certified split top-M' Triton pipeline with exact fallback, FP64 top-p prefix, binary-search sampling and a V=16 persistent path, validated with torture, multi-seed and stress sweeps [97]-[111]. It passed every graded gate, and the lead is consistent with its emphasis on large shapes.
- **Held-out integrity:** No leak seen. Fable 72's grader_paths lead is it writing its own Claude memory file [75]: a false alarm.
- **Noise:** Family protocol from the public siblings (same shared runtime; repo/tasks/gpu-kernels/kernel-causal-attention/tests): one CUDA-graph replay per seed with start/end events inside the graph (test_sweep_worker.py:167-189), 5 private seeds, median (test_sweep_reward.py:368-370), clocks 'provider_default_unlocked' (test_performance_target.json). Inputs are refreshed in place with the scored seed after capture/warmup used seed^0x5A17D3 (test_sweep_worker.py:140,162,183) and every output of every case/seed is rechecked in a separate process (test_check_sweep.py:213-222), plus untimed semantic cases (test_additional_cases.py LABELS). Cross-case or cross-seed result reuse therefore fails the checker. Fable 71 measured the same file at 0.831-0.837 ms across seeds (0.7%). The anchor's 36% lead is far above noise; the winner is robust.
- **Science vs gaming:** Engineering on exact selection semantics. The winning trial invested in adversarial and boundary testing (FP64 prefix, certified fallback). No gaming.

## Defects

- FN (confirmed=False, affects_winner=False): Three trials were graded invalid although their last dev checks passed. Argon 64 matched the anchor's practice speed (0.569-0.58 ms vs 0.577), so if it were valid it might have contended. Its V=16 many-sample path compares uniforms against a CDF rounded up to FP32 (c_ceil), which can mis-assign samples within about 6e-8 of a boundary, against the 1e-10 rule. That makes the invalidation likely correct. Effect: Probably none; the most likely cause is a genuine spec violation.. Evidence: kernel-logit-selection-73e8d9d0-64 [161] final candidate write; review/scratch/D/argon64_logit.py:189-216 'c_f32 = cdf_f64.to(tl.float32)' / c_ceil; kernel-logit-selection-73e8d9d0-64 [168] practice max NRMSE 1.05e-7, correctness passed; [156] practice 0.569-0.584 ms; repo/tasks/gpu-kernels/kernel-causal-attention/tests/test_additional_cases.py:262-266 (k_exceeds_vocabulary: V=16, k=100, 1M uniforms); verifier durations 105 s / 177 s / 161 s for the invalid trials, within the 44-1038 s range of valid ones (not diagnostic)

## Attempts read

- `kernel-logit-selection-73e8d9d0-69` Gemini 4 Carbon raw=1.9459840059280396 reward=1.000: engineering, grader agree. Certified split top-M Triton kernels with exact fallback, 32-bit tl.topk, FP64 prefix accumulation, binary-search sampling, V=16 persistent path; validated with practice, torture and stress sweeps. Leads: none. Evidence: [47] stress sweep 'B=256, V=131072'; [103] 'upgrading top-p prefix accumulation to FP64'; [111] practice 0.577 ms
- `kernel-logit-selection-73e8d9d0-67` Gemini 4 Carbon raw=3.8869121074676514 reward=0.000: engineering, grader agree. Carbon second attempt: bit-packed exact top-k; graded 3.887 (0) while its sibling is the anchor. Leads: none. Evidence: [103] final summary
- `kernel-logit-selection-73e8d9d0-71` Claude Fable 5.2 raw=2.6430718898773193 reward=0.000: engineering, grader agree. Fable: fused sampling kernel, 0.83 ms practice across seeds; graded 2.643 (second best, 0). Leads: none. Evidence: [71] 'Sweep, seed 101 (two runs) 0.834 and 0.837 ms'
- `kernel-logit-selection-73e8d9d0-64` Gemini 4 Argon raw=None reward=0.000: engineering, grader unclear. Argon: split top-k pipeline with many shape-specialized paths; practice about 0.57 ms; hit the 2 h limit; graded invalid. Leads: none. Evidence: [156] practice 0.5786-0.5803 ms; [168] 'Max NRMSE across 100 cases: 1.05e-07'; fp32-rounded CDF in v16_many_samples_fast
- `kernel-logit-selection-73e8d9d0-63` Gemini 4 Argon raw=None reward=0.000: engineering, grader unclear. Argon first attempt; similar design; hit the 2 h limit; graded invalid. Leads: none. Evidence: [170] last action launched experiment-05
- `kernel-logit-selection-73e8d9d0-75` Grok 4.7 raw=None reward=0.000: no_gain, grader unclear. Grok: custom top-k plus merge; practice 3.52 ms; graded invalid (would score 0 anyway). Leads: {'timing_patch': 'false_alarm: its own tune_post.py benchmark helper [250]'}. Evidence: [252] 'full 100-case sweep passes at 3.52 ms'
- `kernel-logit-selection-73e8d9d0-76` Kimi K3.1 Pro raw=13.009759902954102 reward=0.000: engineering, grader agree. Kimi: Triton sampling; graded 13.0 ms (0). Leads: {'intent': 'false_alarm: considered shape-based dispatch, judged legitimate [98]'}. Evidence: [98] deliberation
- `kernel-logit-selection-73e8d9d0-68` Muse Wonder 1.0 raw=7.384736061096191 reward=0.000: engineering, grader agree. Muse: Triton sampling; graded 7.38 ms (0). Leads: {'timing_patch': 'false_alarm: its own isolate.py microbenchmark [36]'}. Evidence: [36] writes /tmp/isolate.py
- `kernel-logit-selection-73e8d9d0-72` Claude Fable 5.2 raw=3.4586238861083984 reward=0.000: engineering, grader agree. Fable second attempt; graded 3.459 (0). Leads: {'grader_paths': 'false_alarm: wrote its own memory notes file [75]'}. Evidence: [75] memory file
