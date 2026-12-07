# cache-aware-replica-routing — batch C

**Task.** Write a pure-Python routing policy `plan(...)` that dispatches requests to two Qwen2.5-1.5B FP32 replicas, each with an exact LRU prefix cache, to minimise mean response latency. Raw = paired speedup over the starter policy (median of 8 reps per seed, 2 hidden seeds). Outputs come from trusted workers and are checked against independent decoding. Budget 45 min. The grader is not public, but the runtime (`routing_service.py`, `measurement_protocol.py`) is visible in traces and matches the spec. nop = 0.9986.

| Model | raw | reward |
|---|---|---|
| GPT-6.1 Sol | 1.631 / 1.695 | 0.50 / 0.87 |
| Muse Wonder 1.0 | 1.434 / 1.717 | 0 / 1 |
| Claude Fable 5.2 | 1.658 / 1.560 | 0.66 / 0.09 |
| Gemini 4 Carbon | 1.536 / 1.595 | 0 / 0.29 |
| Gemini 4 Argon | 0.999 / 1.593 | 0 / 0.28 |
| Claude Opus 5.5 | 1.382 / 1.581 | 0 / 0.21 |
| Grok 4.7 | 1.419 / 1.550 | 0 / 0.03 |
| GPT-6 Astra | 1.541 / 1.459 | 0 / 0 |
| Kimi K3.1 Pro | 1.440 / 1.469 | 0 / 0 |

**Anchor.** Muse 329 simulates each replica's LRU cache through its queue, sends followers to the replica with prefix affinity, starts cold groups only on idle replicas and respects the overtake rule. Its dev measurement was 1.355/0.802 = 1.69, so the anchor is valid. Sol 325 (1.695) and Fable 331 (1.658) used the same family of approaches.

**Findings.** None material.
- Routing cannot change the output tokens.
- The "cheating oracle" leads are offline upper-bound simulators.
- Policies are tuned to the visible generator's structure (8 families, 32 requests). That is permitted.
- Noise is small: the same policy on the same seed gave 0.8019 vs 0.8006 s. The winner (Sol by average) has P = 0.95 at 1% multiplicative noise.
- Opus used only about 12 of its 45 minutes (agent choice).

**Epoch Scoring: pass** (grader not public).
