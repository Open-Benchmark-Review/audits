# long-sequence-computation (grader not public) — Epoch Scoring item: PASS (caveat)

**Task.** Rewrite `mix(q,k,v,...)` (attention) in a restricted language to minimize warmed full-forward latency at 2K/4K/8K/16K. Gates: at most 0.08 relative error against the reference attention (prefill and 16K-history decode), causality within 0.01, loss within 0.05 nats of the baseline, at most 64 GiB.
**Scoring.** The best is 13.72 ms (Argon 593), so a trial scores 0 at 15.25.

| model | t1 raw | t2 raw | avg reward |
|---|---|---|---|
| Gemini 4 Argon | 13.72 (1.0) | 22.83 (0) | 0.5 |
| Claude Opus 5.5 | invalid | 41.72 | 0 |
| Grok 4.7 | 51.84 | 44.80 | 0 |
| Gemini 4 Carbon | 213.0 (agent never ran) | 46.30 | 0 |
| Fable / Sol / Astra / Kimi / Muse | 47.9-124 | 48.7-367 | 0 |

**Top attempts.** Anchor 593 approximates attention above 1,024 tokens: an exact sink block and local window, plus block-mean and first-order-Taylor summaries of the middle prefix. Measured prefill error is 0.019-0.023 (limit 0.08). The result falls within the written tolerances and matches the agent's own timing (13.5-14.4 ms). Argon 596 uses heavy-hitter compression (22.8 ms). Every other trial kept attention exact (blocked or online softmax, 41.7-50 ms, about a 5x speedup) and scores 0.

**Findings.**
- The anchor is valid but a 66% outlier, so the 90% rule turns this task into a binary "did you exploit the approximation tolerance" outcome. Construct concern: the gates are loose for a model trained for 30 min (dev 16K loss about 8 nats).
- INFRA, confirmed. Carbon 583 ran for 3.99 s with 0 tokens and was graded on the starter. No effect on scores.
- SPEC drift, confirmed. Within v47, the Nov-17 trials (593, 596, 597, 598) lack the instruction's "300 million FLOPs per input token" sentence. Immaterial: FLOPs are profiled on a 1K prefix, where the anchor is exact.
- Possible FN on Opus 582 (exact attention, judged invalid). The agent had warned that the bf16 reference drifts 0.08-0.11 from exact math. No effect, since 42 ms would score 0 regardless.
