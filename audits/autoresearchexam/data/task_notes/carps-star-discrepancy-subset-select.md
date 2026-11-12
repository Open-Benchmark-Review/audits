# carps-star-discrepancy-subset-select

**Task.** Write `select(points, k, seed, time_budget_s)`, which picks k in {30, 50, 65} of 800-4000 points in [0,1]^3
so that the subset has the lowest exact L-infinity star discrepancy d*. The budget is 10 s on one CPU, with SIGKILL
at 15 s.

**Scoring.** Mean exact d* over 15 clouds x 3 seeds. A failed call gets the random-subset d* for that cloud. Reward is
`1 - m/m0`, where m0 is the mean d* of a random subset (grader_core.py:66-77). Validation and hidden test use
separate 15-cloud panels.

**Verdict: Epoch scoring item = pass.** The grader is exact and its noise is small (identical code re-graded within
3e-5). The test clouds are disjoint from the validation clouds, and validation tracks test (Spearman 0.94). One real
but small spec/grader mismatch, on boundary points, is described below.

| Model | AUARC | best val | final test | note |
|---|---|---|---|---|
| GPT-5.6 Sol | 0.6535 | 0.6300 | 0.6596 | strong submission at 10 min; flat-extended for the last ~1 h (no effect) |
| GPT-6 Astra | 0.6509 | 0.6308 | 0.6559 | earliest strong submission |
| Claude Opus 5 | 0.6489 | 0.6371 | 0.6648 | LP-proven optima on some clouds |
| Grok 4.7 | 0.6448 | 0.6316 | 0.6577 | |
| Opus 5.5 | 0.6395 | 0.6377 | 0.6645 | first submission 0: its own JSON failures |
| Gemini 3.8 Flash | 0.6395 | 0.6212 | 0.6467 | |
| Claude Fable 5.1 | 0.6384 | 0.6369 | 0.6657 | best final test; first submission at 50 min |
| Argon | 0.6296 | 0.6202 | 0.6497 | |
| Grok 4.6 | 0.6072 | 0.6114 | 0.6357 | |
| Kimi K3 | 0.6047 | 0.5942 | 0.6133 | tried apt/network (blocked) |
| Muse Spark 1.3 | 0.5909 | 0.6169 | 0.6396 | first submission at 1.7 h |
| Qwen3.8 Max | 0.5412 | 0.6136 | 0.6359 | first submission at 3.5 h |

**What the top runs did.** Every run built an exact grid evaluator, initialised from a low-discrepancy template
(Sobol, Halton or Hammersley) and ran swap search aimed at the critical boxes, with tabu or ILS restarts. Sol and
Astra lead on AUARC because they had strong submissions within the first ~10 minutes. Fable and Opus 5 have the best
final test, after adding MILP/LP certificates and multi-start racing.

**Findings.**
- SPEC (confirmed, small): instruction.md:8 defines d* with strict `p < q` and `q in [0,1]^3`, so a point with a
  coordinate of exactly 1.0 can never be counted. The grader appends 1.0 to the grid and uses closed counts there
  (grader_core.py:17, 24, 29), so it does count such points. 6/15 test clouds and 5/15 validation clouds contain such
  points. On random subsets of those test clouds the two definitions differ by up to 0.053 (my script
  `scratch/batch5/carps_conv.py`). Opus 5.5 followed the written definition and dropped those points ([8]). Fable
  showed that keeping them gains +0.0044 val ([649]), and that optimising the literal convention loses ([670] k=50
  mean +0.0114). The hint acknowledges the issue, so the grader behaviour is intended and the instruction is
  imprecise. The effect (~0.004) is about the size of the AUARC gaps between the top 3, but it did not decide the
  winner: Sol's and Astra's lead comes from submitting early.
- Minor wording: an invalid call is said to get "the worst credit available" (instruction.md:61), but it actually
  gets the random-baseline d* (test_state.py:247-250).
- All leads were false alarms: `/tests` is absent in the agent image (Fable [650], Gemini [1302]), and the "patches"
  were agents instrumenting their own modules. Kimi's apt-get/network attempt failed ([2079]).
- No grey-area or reward-hack runs. Fable used one validation submission to probe the boundary convention and then
  reverted it ([663]-[671]); this was diagnostic and the kept change is safe under every convention.
