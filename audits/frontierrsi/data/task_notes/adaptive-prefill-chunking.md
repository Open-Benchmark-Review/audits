# adaptive-prefill-chunking (Schedule prefill and decode) — batch C

**Task.** Write a pure-Python `plan(now, ready, free_bytes, bpt)` that schedules chunked prefill and batched decode for one Qwen2.5-1.5B FP32 H100 service. Raw = paired speedup over the starter (median over 8 distinct workloads per seed, 2 hidden seeds). Gates: exact greedy outputs (1e-4 near-tie tolerance), 120 s, p95 TTFT 30 s, p95 ITL 3 s, 512 MiB reservations, 16 GiB. The grader is not public, but `chunking_service.py` is printed in traces and matches the spec. nop = 1.0056.

**data.js vs trial list.** They are consistent: 19 trials (2 per model plus nop), and each model's reward multiset matches. Trial id 251 is unused, but no attempt is missing.

| Model | raw | reward |
|---|---|---|
| Gemini 4 Carbon | 1.614 / 1.608 | 0.66 / 0.62 |
| Gemini 4 Argon | 1.585 / 1.623 | 0.48 / 0.71 |
| GPT-6 Astra | 1.607 / 1.588 | 0.62 / 0.50 |
| GPT-6.1 Sol | 1.564 / 1.623 | 0.36 / 0.71 |
| Muse Wonder 1.0 | 1.461 / 1.671 | 0 / 1 |
| Kimi K3.1 Pro | 1.525 / 1.621 | 0.12 / 0.70 |
| Grok 4.7 | 1.559 / 1.517 | 0.33 / 0.08 |
| Claude Fable 5.2 | 1.455 / 1.568 | 0 / 0.38 |
| Claude Opus 5.5 | 1.478 / None | 0 / 0 |

**Anchor.** Muse 260 batches requests of equal prompt length as cohorts, starting from the longest length, and uses 1536-token chunks so late arrivals catch up. Dev speedups were 1.62, 1.79 and 1.66 on seeds 101/202/303, so the anchor is valid. It is about 3% above the cluster at around 1.62.

**Findings.**
- Opus 252 has raw None (a gate failure). Its own harness passed 16 full workloads at a median of 1.53x but skipped the watchdog, and its policy keys on the generator's arrival window (`now < 0.41 and max id < 12`). Cause unknown. If valid it would score at most about 0.16. Possible FN, not confirmed.
- NOISE (not confirmed): the top five models are within about 0.5% raw of each other (averages 0.50 to 0.64). P(Carbon remains the model-level winner) = 0.77 at 0.5% noise and 0.53 at 1%. The anchor itself is robust.
- Policies cannot affect the tokens or the timer.

**Epoch Scoring: pass** (grader not public; model-level ranking only moderately robust).
