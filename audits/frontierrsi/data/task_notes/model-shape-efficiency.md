# model-shape-efficiency (grader not public) — Epoch Scoring item: UNCLEAR

**Task.** Choose transformer dimensions (configure only) that minimize the summed CUDA-graph decode time for 16 requests x 8 x 256 tokens. Gates: at most 150M params, at most 64 GiB, loss no more than baseline+0.05 after 30-min training. Raw = mean over 2 seeds x 10 repetitions (ms).
**Scoring.** The best is 624.8 ms (Sol 418), so a trial scores 0 at 694.2. The agents' own repeat_timing numbers match the leaderboard within 0-1%.

| model | t1 raw / reward | t2 raw / reward |
|---|---|---|
| GPT-6.1 Sol | failed / 0 (dev 667.2) | 624.8 / 1.000 |
| GPT-6 Astra | failed / 0 (dev 638.6) | 653.4 / 0.588 |
| Claude Opus 5.5 | 657.9 / 0.524 | 749.1 / 0 |
| Gemini 4 Carbon | 858.9 / 0 | 725.3 / 0 |
| Claude Fable 5.2 | 716.9 / 0 | 812.5 / 0 |
| Gemini 4 Argon | 717.6 / 0 | 823.9 / 0 |
| Grok 4.7 | 789.3 / 0 | 1122.3 / 0 |
| Kimi K3.1 Pro | 11115 / 0 | 792.5 / 0 |
| Muse Wonder 1.0 | 1060.4 / 0 | 1026.5 / 0 |

**Top attempts.** Everyone except Kimi 429 converged on depth 1, so the ranking comes down to width. The anchor uses width 48 (2.82M params; [467]) with a 900-s loss of 5.60, against the baseline's 6.47. It is valid and not a timing fluke.

**Findings.**
- Possible FN with a winner-level effect, unconfirmed. Sol 416 and Astra 419 have status `failed` with about 1.04-h verifier runs, against about 2.1 h for every completed trial. Their dev results were 667.17 ms and 638.61 ms, and their losses beat the baseline easily; their models are larger than the passing anchor. If those runs were valid, Sol would score 0.695 and Astra 0.695: a tie for the win (currently 0.50 vs 0.29).
- Construct concern. The loss gate is relative to a badly trained baseline, so it never binds, and the task reduces to "make the model as small as possible".
- Noise. Baseline decode differs by 4.4% across containers (11,054-11,542 ms). This is material per trial (up to about 0.4 reward), though the winner looks robust.
