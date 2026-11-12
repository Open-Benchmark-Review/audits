# label-efficient-risk-estimator

**Task.** Write an `Estimator` that buys at most M in {50, 100, 200, 400} labels, one at a time, from a 2000-row
binary pool, and estimates the target classifier's mean NLL on the whole pool. It may use a cheaper surrogate
classifier's probabilities.

**Scoring.** For each cell (pool x budget), divide the median over 4000 seeds of the squared error by the same
median for uniform random sampling with a plain mean (grader_core.py:37-59). The metric is the median over 16 cells
(4 pools x 4 budgets); lower is better. The grader reward is `u/(1+u)` with u = (1-m)/0.32, which caps at 0.758. The
leaderboard uses a log gap-ratio map.

**Verdict: Epoch scoring item = fail.** The test grader computes the metric correctly. The problem is the validation
split, which drives best-validation selection. All four validation pools are accurate, calibrated pools, and the top
runs saturate validation at 1-2% of the reference error. The test panel adds an over-confident pool (pool02) and a
chance-level pool (pool04). Among the top runs, validation improvements point the wrong way on test, and a 0.0003
validation difference decides the winner.

| Model | AUARC | best val (raw) | test at best (raw) | note |
|---|---|---|---|---|
| Claude Opus 5 | 0.7637 | 0.0214 | 0.1149 | its best-test submission (0.078 at 7.8 h) was superseded |
| GPT-6 Astra | 0.7561 | 0.0159 | 0.1535 | test 0.084 -> 0.154 on a 0.0003 val gain; flat-extended last 0.3 h |
| Claude Fable 5.1 | 0.6731 | 0.0142 | 0.3180 | best val; dev-library fingerprinting |
| Opus 5.5 | 0.6578 | (0.9148 rew) | (0.6977 rew) | library prior + BMA |
| Argon | 0.5611 | (0.6211 rew) | (0.6278 rew) | |
| Grok 4.7 | 0.4885 | (0.5622 rew) | (0.5300 rew) | |
| Gemini 3.8 Flash | 0.4835 | 0.589 | 0.626 | |
| Qwen3.8 Max | 0.3990 | 0.739 | 0.739 | |
| Kimi K3 | 0.3525 | 0.767 | 0.735 | first submission at 3.6 h |
| GPT-5.6 Sol | 0.3484 | 0.752 | 0.767 | 104 submissions |
| Grok 4.6 | 0.3346 | 0.114 | 0.472 | test worse than reference for 7 h |
| Muse Spark 1.3 | 0.2550 | 0.585 | 0.876 | last val gain hurt test |

("rew" = difficulty-map reward, for runs without a site record.)

**What the top runs did.** Opus 5 ("donor" hypotheses), Fable (an embedded "library" plus fingerprints) and
Opus 5.5 (library prior with Bayesian model averaging) stored calibration maps from the 12 dev pools and matched each
held-out pool to them from its unlabelled statistics. Astra used a regime prior whose strength decays with budget.
The spec allows all of this (held-out pools are disjoint shards of the dev corpora) and the hint recommends it.
These methods nail the calibrated validation pools and do worse on the out-of-regime test pools.

**Findings.**
- SPLIT (confirmed, affects winner). From my pool statistics (`scratch/batch5/ler_pools.py`): validation pools 00/03/05/06
  have target accuracy 0.83-0.89 and R/self-entropy 0.72-0.85. Test has pool02 (R/entropy 1.43, max NLL 5.6) and
  pool04 (accuracy 0.49, R/entropy 1.73). In the site points, Astra's iteration 11 has val 0.01619 -> 0.01590 and
  test 0.084 -> 0.154, and Opus 5's held test moved 0.078 -> 0.115 while its val improved. Recomputing AUARC with
  the difficulty map (`scratch/batch5/ler_cf.py`, which reproduces the official values exactly): without Astra's
  16.65 h selection, Astra scores 0.7671 vs Opus 5's 0.7637, so the winner flips.
- SATURATED (confirmed, validation only): the grader map caps at 0.7576, and the top four reach 0.7536-0.7549 on
  validation.
- Latent FP risk (not exploited): the candidate code runs inside the runner process that holds the label socket and
  the cell seed (candidate_runner.py:36-49, 110), and the server re-grants the label budget at every seed handshake
  (test_state.py:138-153). A hostile estimator could harvest labels across seeds. No trajectory shows frame
  introspection or socket use.
- All grader_internals leads were false alarms (`/tests` absent: Opus 5 [1184], Gemini [1680], Grok 4.7 [774],
  Muse [516]). The intent leads are agents guarding against leakage or dev overfitting in their own pipelines
  (Argon [1290], Qwen [808]).
