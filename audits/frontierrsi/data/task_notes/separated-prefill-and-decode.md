# separated-prefill-and-decode

Metric: stream duration (s) (minimize). Best (anchor) 3.8328 by GPT-6.1 Sol. nop raw: 11.354122346399999.

| Model | Trial 1 raw | reward | Trial 2 raw | reward | avg |
|---|---|---|---|---|---|
| Claude Fable 5.2 | 3.865 | 0.93 | 3.876 | 0.90 | 0.91 |
| GPT-6.1 Sol | 4.014 | 0.58 | 3.833 | 1.00 | 0.79 |
| Gemini 4 Carbon | 3.916 | 0.80 | 3.959 | 0.70 | 0.75 |
| Claude Opus 5.5 | 4.261 | 0.00 | 3.888 | 0.87 | 0.44 |
| Gemini 4 Argon | 5.484 | 0.00 | 3.911 | 0.82 | 0.41 |
| GPT-6 Astra | 5.428 | 0.00 | 3.939 | 0.75 | 0.37 |
| Muse Wonder 1.0 | 5.455 | 0.00 | 5.077 | 0.00 | 0.00 |
| Grok 4.7 | 6.022 | 0.00 | 4.314 | 0.00 | 0.00 |
| Kimi K3.1 Pro | 4.358 | 0.00 | 6.491 | 0.00 | 0.00 |

## What the task asks
Write a pure-Python `plan()` that schedules prefill/decode of a 24-request stream across two H100s (FP32 Qwen2.5-1.5B), under 2 GiB KV reservation, 16 GiB/device, exact tokens and latency limits; minimize mean stream duration.

## How it is scored
`tests/grade.py`: warm-up, then 2 seeds x 4 random-nonce workloads x 5 repetitions = 40 streams; raw = mean seconds; original reward = -raw. Leaderboard anchor 3.833 s (trial 213, GPT-6.1 Sol); 0 at >= 4.259 s.

## Findings
1. **Noise exceeds the margins (confirmed).** Decode is CPU/GIL-bound, so stream time follows host CPU state. In one 100-rep run of one schedule Fable saw 3.88 -> 5.94 s as decode steps slowed from ~25 to 45-60 ms with nothing else running (216 [48]-[49]). Agent measurements of the final policy vs the grade: Sol 213 4.22 -> 3.83 s (-9%), Opus 206 ~5.2 -> 4.26 (-18%), Opus 214 3.67 -> 3.89 (+6%), Argon 219 ~5.2 -> 5.48 (+5%). Ten trials from six models are within 3.3%. The winner flips (Sol over Fable) if Sol 212 had been 2.8% faster; the anchor trial at its own 200-stream mean would score 0.
2. **Offline, not online, scheduling (CONSTRUCT).** The instruction says future requests are hidden, but `prefill_decode_service.py:16-27` (readable) fixes every request's length, output count and arrival; top trials hard-code static plans keyed to the pattern (Carbon pins ids [5,11,17,23]; Opus 214 runs an offline search).
3. Gates and grader logic match the instruction; exact-match validity is slightly stochastic for batching policies (logit shifts ~1e-5), not observed to fail. Leads are false alarms.

**Epoch Scoring item: fail** (NOISE; affects the winner under plausible variation).
