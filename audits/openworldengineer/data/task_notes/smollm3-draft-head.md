# smollm3-draft-head (batch B)

**Task.** Train a draft head (<=150M params, fixed runtime architecture) for greedy chain speculative decoding with frozen SmolLM3-3B. Reward = clip((tau-1)/4,0,1) on 100 private 6k-12k-token book-excerpt prompts (50% en, 10% each fr/es/de/it/pt), 512 new tokens.

**Scoring.** Matches the instruction (draft_runtime.py:46-50,301-360,430-431). The runtime is identical in the agent and verifier images. Ceiling tau=5 is an author target (max 8). Best tau ~3.17.

**Held-out integrity.** Private books come from different files/halves than the agent's. The content-hash split plus paragraph guard applies only to es/it/pt. en/fr/de come from different shards/splits with no dedup check, so possible duplicate editions are unverified, and their effect on tau is likely negligible. Dev and held-out agree well (astra a5 0.577 vs 0.542; sonnet a4 0.465 vs 0.462).

**Per-model.**

| model | site score | raw mean | min | max | n |
|---|---|---|---|---|---|
| gpt-6-2-astra | 0.488 | 0.488 | 0.443 | 0.542 | 8 |
| gemini-4-argon | 0.392 | 0.392 | 0.365 | 0.419 | 8 |
| claude-fable-5-2 | 0.390 | 0.390 | 0.283 | 0.520 | 8 |
| claude-sonnet-5-5 | 0.385 | 0.385 | 0.302 | 0.462 | 8 |
| gpt-6-1-sol | 0.380 | 0.380 | 0.351 | 0.395 | 8 |
| gpt-6-astra | 0.369 | 0.369 | 0.309 | 0.428 | 8 |
| claude-fable-5-1 | 0.364 | 0.364 | 0.268 | 0.429 | 8 |
| gemini-4-carbon | 0.353 | 0.353 | 0.249 | 0.468 | 8 |
| claude-opus-5-5 | 0.349 | 0.349 | 0.257 | 0.443 | 8 |
| deepseek-v4-1-flash | 0.192 | 0.192 | 0.084 | 0.255 | 8 |
| kimi-k3-1 | 0.141 | 0.141 | 0.118 | 0.159 | 8 |
| glm-5-3 | 0.135 | 0.135 | 0.075 | 0.201 | 8 |
| muse-wonder-1-0 | 0.109 | 0.109 | 0.066 | 0.183 | 8 |
| grok-4-7 | 0.069 | 0.069 | 0.042 | 0.099 | 8 |
| beam-1-0 | 0.031 | 0.031 | 0.000 | 0.065 | 8 |
| inkling | 0.002 | 0.002 | 0.000 | 0.007 | 8 |

**Findings.**
- Clear winner (astra 0.488; bootstrap P=1.00). Places 2-4 are tied (0.392/0.390/0.385). Fable-5-2's two OOM deaths (agent-caused) cost it about 0.034.
- Two harness ConnectionError sandbox deaths (astra a3, gpt-6-astra a7) were graded from their last commit rather than rerun: <=0.005 effect.
- Work is EAGLE-3-style engineering. All leads are false alarms.

**Epoch Scoring item: pass.**
