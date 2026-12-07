# speculative-draft-training (grader not public) — Epoch Scoring item: FAIL

**Task.** Submit `train.py` that trains a draft model for Qwen3-8B speculative decoding in 1,800 s. Raw = absolute ms per generated token (FP32 target, exact greedy required) on 100 private prompts, averaged over 2 training seeds.
**Scoring.** The best is 9.879 ms/token (Fable 107), so a trial scores 0 at 10.977.

| model | t1 raw / reward | t2 raw / reward |
|---|---|---|
| Claude Fable 5.2 | 9.879 / 1.000 | 10.491 / 0.443 |
| GPT-6.1 Sol | 11.750 / 0 | 10.097 / 0.801 |
| Claude Opus 5.5 | 10.688 / 0.263 | 10.855 / 0.110 |
| Carbon / Argon / Astra / Grok / Muse / Kimi | 11.2-22.6 / 0 | 11.7-19.7 / 0 |

**Top attempts.** All top attempts distill from the target's own greedy rollouts and hidden states into small attention or MLP drafts with multi-step unrolled training. The anchor 107 is a legitimate 54.5M-parameter 1-block attention draft.

**Finding (NOISE, confirmed): absolute latency is measured in heterogeneous containers.**
- The verifier runs in the agent's own container (it starts seconds after the agent ends).
- The trusted probe (same 40 dev prompts, 256 tokens, 9,573 timed tokens) measured plain target decoding at 23.82 ms/token in Sol 97's container. The same probe gave 18.2-18.8 in Sol 106's, 19.45-20.31 in 107's, 19.1-20.8 in 108's (9% drift within one container) and about 21.6 in Opus 104's.
- That is roughly 30% speed variation, against a 10% window in which 1% equals 0.09 reward.
- Sol 97 had a better speedup than Sol 106 (1.894x vs 1.724x) yet scored 0 (11.75) against 0.80 (10.10). Final and dev latencies track each other in both runs (ratios 0.934 and 0.926).
- Normalized to 106's container, 97 would be about 9.3 ms, which would re-anchor the task.
- On speed ratios the top models are indistinguishable (Opus 104 1.92x, Fable 107 about 1.91x, Sol 97 1.89x), so the task winner is not robust.

Held-out integrity: the evaluation prompts are private and nothing was reachable. Leads (grader_paths, timing_patch) are false alarms.
