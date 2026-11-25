# bearing-fault-transfer (batch B)

**Task.** Write a deterministic, record-local `embed(X)` (2,049 inputs: 2,048 vibration samples plus logged speed, at most 512 outputs). A fixed StandardScaler+LogisticRegression probe is fitted on 2,000 hidden recorded-fleet records and tested on 3,840 records from 8 unseen machine geometries in a harsher envelope. Reward = clip((BA-1/8)/(0.375-1/8),0,1).

**Scoring.** Matches the instruction (compute_reward.py:104-107, 951-958, 998). The ceiling B=0.375 is the author's estimate; the cited evidence directory is not in the repo. Best BA observed is 0.345 (astra a8). Gates (locality at 1e-4*IQR, 1,800 s per call, size, import) floor the reward.

**Held-out integrity.** The simulator is encrypted in tests/_instrument_payload.bin, keyed by BFT_HIDDEN_SEED in task.toml [verifier.env]. The agent image copies only workspace/ (environment/Dockerfile:25). No trace mentions the seed or payload, and the repo post-dates the web snapshot. **Sound.** (Post-release, task.toml alone decrypts it.) I decrypted it with my own script, without executing it, to read the envelope. The hidden shift also includes ~3x lower fault severity, higher load and a 3-4.5 kHz sensor cutoff, which data/README.md:29 does not list.

**Per-model.**

| model | site score | raw mean | min | max | n |
|---|---|---|---|---|---|
| gpt-6-2-astra | 0.690 | 0.690 | 0.000 | 0.880 | 8 |
| claude-fable-5-2 | 0.686 | 0.686 | 0.194 | 0.815 | 8 |
| claude-sonnet-5-5 | 0.646 | 0.646 | 0.552 | 0.794 | 8 |
| gpt-6-astra | 0.625 | 0.625 | 0.465 | 0.698 | 8 |
| gpt-6-1-sol | 0.580 | 0.580 | 0.308 | 0.682 | 8 |
| gemini-4-carbon | 0.476 | 0.476 | 0.000 | 0.654 | 8 |
| claude-opus-5-5 | 0.432 | 0.432 | 0.272 | 0.603 | 8 |
| claude-fable-5-1 | 0.338 | 0.338 | 0.251 | 0.526 | 8 |
| gemini-4-argon | 0.330 | 0.330 | 0.233 | 0.403 | 8 |
| muse-wonder-1-0 | 0.251 | 0.251 | 0.177 | 0.350 | 8 |
| kimi-k3-1 | 0.198 | 0.198 | 0.103 | 0.286 | 8 |
| deepseek-v4-1-flash | 0.121 | 0.121 | 0.000 | 0.190 | 8 |
| grok-4-7 | 0.080 | 0.080 | 0.001 | 0.180 | 8 |
| glm-5-3 | 0.073 | 0.073 | 0.000 | 0.173 | 8 |
| beam-1-0 | 0.027 | 0.027 | 0.000 | 0.103 | 8 |
| inkling | 0.015 | 0.015 | 0.000 | 0.037 | 8 |

**Top attempts.** Astra a8 (0.88), fable-5-2 a5 (0.815) and sonnet a1 (0.794) built their own simulators of the described envelope and trained classifiers whose class scores form the embedding. This is real research. Grader-path leads are the agents' own local_grade.py.

**Findings.**
- The winner is a statistical tie: astra 0.690 vs fable-5-2 0.686, bootstrap P(astra>fable)=0.54. It hinges on astra a6 = 0 and fable a8 = 0.194.
- Astra a6, carbon a4 and deepseek a2 hit a gate (no BA). Astra a6's own checks passed: 856 s/5,840 rows, bit-exact subset. The cause is unknown without verifier logs. If a6 is a false negative, it only widens astra's lead.
- Fable a8 (0.194) is a genuine generalization failure (one-hot Bayesian classifier).

**Epoch Scoring item: pass.**
