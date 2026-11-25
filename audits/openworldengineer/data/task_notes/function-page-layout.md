# function-page-layout (batch C)

**Task.** Order 15,306 Organic Maps functions (aarch64 build) so that unseen startups touch fewer 4 KB code pages over 4 cumulative checkpoints. Inputs: 24 training startup traces, a call graph and a size/address table. Graded on 20 held-out startups across 6 families, some with features absent from training.

**Scoring.** Per startup: min(1, log(B/P)/log(B/I)), 0 unless it improves on the first-use baseline. Reward = worst family mean / 0.40, capped at 1. This matches the instruction (instruction.md:7-9; tests/pages.py; tests/grade.py:151-175). The agent's harness/pages.py is identical to the grader's.

**Anchors.** BOUND_RAW = 0.40 is an estimate (grade.py:42-45: 0.353 best training-only order seen, 0.446 with foreknowledge of hidden startups). GPT-6.2 Astra exceeds it in 7/8 attempts (raw 0.40-0.48, four above 0.446), so it saturates at 1.0.

**Held-out integrity.** Sound. The hidden traces are only in tests/ and disjoint from training (enforced in grade.py:127). callgraph.json is whole-program (it covers 92.8% of never-executed functions and has 35,523 edges among them), so it is not a record of the hidden startups. The submission is a permutation file, so nothing of the agent's runs at grade time.

**Per-model.**

| model | site score | raw mean | min | max | at floor | n |
|---|---|---|---|---|---|---|
| gpt-6-2-astra | 0.995 | 0.995 | 0.961 | 1.000 | 0 | 8 |
| gpt-6-astra | 0.869 | 0.869 | 0.773 | 0.982 | 0 | 8 |
| gpt-6-1-sol | 0.796 | 0.796 | 0.613 | 0.994 | 0 | 8 |
| claude-fable-5-2 | 0.722 | 0.722 | 0.598 | 0.872 | 0 | 8 |
| gemini-4-argon | 0.565 | 0.565 | 0.000 | 0.749 | 1 | 8 |
| claude-sonnet-5-5 | 0.537 | 0.537 | 0.226 | 0.733 | 0 | 8 |
| muse-wonder-1-0 | 0.456 | 0.456 | 0.164 | 0.786 | 0 | 8 |
| gemini-4-carbon | 0.440 | 0.440 | 0.213 | 0.621 | 0 | 8 |
| kimi-k3-1 | 0.437 | 0.437 | 0.078 | 0.646 | 0 | 8 |
| claude-fable-5-1 | 0.436 | 0.436 | 0.073 | 0.740 | 0 | 8 |
| claude-opus-5-5 | 0.400 | 0.400 | 0.062 | 0.652 | 0 | 8 |
| glm-5-3 | 0.265 | 0.265 | 0.000 | 0.576 | 2 | 8 |
| deepseek-v4-1-flash | 0.254 | 0.254 | 0.078 | 0.703 | 0 | 8 |
| grok-4-7 | 0.236 | 0.236 | 0.000 | 0.403 | 2 | 8 |
| beam-1-0 | 0.116 | 0.116 | 0.000 | 0.312 | 3 | 8 |
| inkling | 0.072 | 0.072 | 0.000 | 0.260 | 2 | 8 |

**Top attempts.**
- GPT-6.2 Astra a1 (raw 0.482): CV-tuned simulated-annealing page packing and chain merging.
- GPT-6.1 Sol a7 (0.994): selected its layout by robustness to synthetic startups and perturbed interleavings ([180]).
- GPT-6 Astra a6 (0.982) and Fable 5.2 a4 (0.872): LOO-validated family-aware layouts.

In-sample scores predict hidden poorly (e.g. DeepSeek a1 0.31 -> 0.03), so overfitting to the 24 public startups is penalized as intended.

**Findings.**
- SATURATED (confirmed, no rank change): GPT-6.2 Astra 0.995 capped vs 1.107 uncapped; next model 0.869.
- KNIFE_EDGE (by design): the worst-of-6-families rule with 2-startup families zeroes attempts with in-sample minima up to 0.41 (GLM a2, Grok a5).
- Leads are false alarms ("monkeypatch" in own code, a shell variable named curl, agents warning themselves about LOO leakage).

**Epoch item: pass.**
