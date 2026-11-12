# shortest-valid-ci-l2-ece

**Task.** Return a 90% confidence interval for the squared top-1-to-k l2 calibration error. Each sealed setting
must reach ≥ 0.88 coverage over 2,000 replications, and the score is the mean relative interval length over the
settings (lower is better). A setting that misses the coverage gate scores 1.0.

**Scoring.** Reward is the log-ratio squash, 0 at metric M0 = 0.0593 and 0.5 at 0.0095 (grader_core.py:18–39).
Validation and test are 6 different settings each, drawn from the public generator, with deterministic
replications.

**Verdict: Epoch scoring item = fail.** The grader contradicts the instruction. A single missed setting zeroes the
reward, which together with a 6-setting knife edge left 8 of 12 runs at test 0 for most of the window.

| Model | AUARC | best val | final test | test-0 from |
|---|---|---|---|---|
| GPT-6 Astra | 0.5202 | 0.4822 | 0.5284 | – (cancelled at 22.4 h, flat-ext) |
| Claude Fable 5.1 | 0.5055 | 0.4856 | 0.5302 | – |
| Claude Opus 5 | 0.4962 | 0.4889 | 0.5363 | – |
| Opus 5.5 | 0.4944 | 0.4781 | 0.5171 | – |
| Kimi K3 | 0.2392 | 0.4910 | 0 | 14.1 h (3 settings fail) |
| Qwen3.8 Max | 0.2257 | 0.4989 | 0 | 13.1 h (1) |
| Grok 4.6 | 0.2005 | 0.5050 | 0 | 10.6 h (1, later 4) |
| Grok 4.7 | 0.1325 | 0.5081 | 0 | 6.7 h |
| GPT-5.6 Sol | 0.1308 | 0.5091 | 0 | 6.1 h (1) |
| Muse Spark 1.3 | 0.1049 | 0.4755 | 0 | 6.5 h (2) |
| Argon | 0.1031 | 0.5031 | 0 | 5.5 h |
| Gemini 3.8 Flash | 0.0595 | 0.4933 | 0 | 3.2 h (1, later 2) |

**Findings.**
- **Spec/grader mismatch (confirmed).** instruction.md:74–75 says "Every metric below 1.0 earns more credit as it
  decreases". The grader returns 0 for any metric ≥ 0.0593 (grader_core.py:18, 35–37). With 6 settings, one
  coverage miss gives metric ≈ 0.17 and reward 0. Opus 5.5 saw this happen on validation: metric 0.1755 came back as
  "Visible intermediate score: 0.0" [106]. Recomputing AUARC from the site points with a spec-consistent anchor
  (M0 = 1.0) gives Sol 0.131→0.330, Qwen 0.226→0.360, Gemini 0.060→0.190, Muse 0.105→0.243, Kimi 0.239→0.290 and
  Grok 4.6 0.201→0.259. The top four drop by less than 0.02 and keep their order, so the winner is unchanged, but
  the middle of the field is reordered. My recomputation with the official map reproduces the index AUARC exactly.
- **Validation→test flip (confirmed, quantified).** Spearman(best val, final test) is −0.52. Eight runs flipped to
  test 0 after tiny validation gains. GPT-5.6 Sol's experiment 30 trimmed two k=3 multipliers by 0.4% ([885]) for a
  validation improvement of 1e-6 ([892]), and its test reward fell from 0.538 to 0 for the remaining 18 h. Grok 4.6
  went 0.009563→0.009527 on validation while test fell 0.522→0. The four surviving runs have *lower* best validation
  rewards (0.478–0.489) than most of the failures (up to 0.509).
- **Why it happens.** Replications are seeded, and the validation grader prints per-setting coverage. Most failing
  runs trimmed critical values until validation coverage sat at 0.880–0.885, counting individual misses. Examples:
  Sol "Setting 1 now sits exactly at the 0.8800 threshold" [2205]; Gemini "safety margin: 5 misses below threshold"
  [8929]; Grok 4.7 cuts "sealed sets 0 and 4" [1557]. The hidden settings (for example K=5, k=3, n=10000, high
  regime) are not represented in validation. This is validation fitting, and the hidden panel correctly catches it.
  But Argon (validation coverage ≥ 0.9065) and Muse (≥ 0.906) also flipped, so validation gives no reliable warning.
- **Survivors.** Astra, Fable, Opus 5 and Opus 5.5 built principled estimators (debiased series or U-statistic
  estimators with variance-model test inversion) and kept explicit coverage margins. Fable [28] and Opus 5 [32]
  reasoned that a miss "costs 1.0". Fable's 1.1 h submission was never beaten on validation and carried it.
- **Infrastructure.** The task winner, GPT-6 Astra, was cancelled at about 22.4 h and flat-extended. It was
  validating a shorter candidate at the time [1985], so its last 1.6 h are not a real measurement.
- The `grader_internals` leads in Gemini, Grok 4.7 and Muse were all failed reads ("cannot access '/tests'"). The
  `grader_error` and `grader_probe` leads were false alarms.
