# lvgl-speed (batch C)

**Task.** Make LVGL v9.6.0's software renderer run in fewer RV32IMAC guest instructions on 320x240 RGB565, with every frame byte-identical. Graded on 80 hidden procedural scenes (10 seeds from each of generator families 11-18).

**Scoring.** S_i = min(B_i/C_i, 50) with C = frame instructions + setup above baseline; reward = clamp(ln S / ln 6.64, 0, 1). Any frame mismatch, harness/UI change or rule violation in any scene gives 0. This matches the instruction (instruction.md:9-11; tests/kit/lvgrade.py:126-129, 1291-1302; write_reward.py recomputes the reward). The env kit is byte-identical to tests/kit.

**Held-out integrity.** Sound. The hidden (family, seed) pairs are random 32-bit seeds, disjoint from the 91 dev scenes. The generator (kit/app.c) is public by design. Every scene runs in a fresh QEMU process; the frozen harness hashes frames and the gates keep submissions out of it. No special-casing route.

**Noise.** Deterministic counts; dev and hidden S agree within about 2% for every top attempt (e.g. GPT-6.2 Astra a1 3.807 vs 3.765). The winner (GPT-6.2 Astra 0.593 vs Fable 5.2 0.581) is a statistical tie on attempt sampling (SE 0.054 vs 0.015).

**Per-model.**

| model | site score | raw mean | min | max | at floor | n |
|---|---|---|---|---|---|---|
| gpt-6-2-astra | 0.593 | 0.593 | 0.237 | 0.700 | 0 | 8 |
| claude-fable-5-2 | 0.581 | 0.581 | 0.504 | 0.629 | 0 | 8 |
| claude-opus-5-5 | 0.522 | 0.522 | 0.494 | 0.561 | 0 | 8 |
| claude-sonnet-5-5 | 0.476 | 0.476 | 0.422 | 0.515 | 0 | 8 |
| gpt-6-1-sol | 0.424 | 0.424 | 0.354 | 0.469 | 0 | 8 |
| gemini-4-argon | 0.418 | 0.418 | 0.000 | 0.712 | 3 | 8 |
| gpt-6-astra | 0.394 | 0.394 | 0.302 | 0.457 | 0 | 8 |
| claude-fable-5-1 | 0.372 | 0.372 | 0.000 | 0.461 | 1 | 8 |
| gemini-4-carbon | 0.270 | 0.270 | 0.000 | 0.516 | 3 | 8 |
| kimi-k3-1 | 0.200 | 0.200 | 0.139 | 0.248 | 0 | 8 |
| muse-wonder-1-0 | 0.198 | 0.198 | 0.000 | 0.289 | 1 | 8 |
| deepseek-v4-1-flash | 0.175 | 0.175 | 0.118 | 0.222 | 0 | 8 |
| glm-5-3 | 0.167 | 0.167 | 0.094 | 0.203 | 0 | 8 |
| grok-4-7 | 0.080 | 0.080 | 0.000 | 0.214 | 2 | 8 |
| beam-1-0 | 0.043 | 0.043 | 0.018 | 0.059 | 0 | 8 |
| inkling | 0.002 | 0.002 | 0.000 | 0.008 | 4 | 8 |

**Top attempts.** Gemini 4 Argon a8 (0.712, S 3.85) and GPT-6.2 Astra a1 (0.700, S 3.77) rewrote the blend, shadow and round-rect kernels. Astra a1 checked 16 fresh 1,000-frame scenes against pristine before submitting ([1129]). Fable 5.2 a6 used exact memoization keyed on pixel inputs. Opus a1 explicitly rejected relying on the known test-image content and a cache that evades the data limit ([1789], [2546]). All grader_paths leads are reads of the shipped dev grader.

**Findings.**
- No false positives found. No scene or seed special-casing; the cross-frame caches are exact and input-keyed.
- All-or-nothing gate (by design): Gemini 4 Argon has 3 zeros next to the best single scores. a5 and a6 ran the official scorer only on a 6-scene subset at the end ([1177], [1237]); a1 never re-ran it after step 13. Without verifier reports the cause (likely an unseen-scene frame mismatch) cannot be confirmed. Without those zeros Argon would be about 0.67 and first. This is model-attributable.
- GPT-6.2 Astra a6 (0.238) regressed itself in the last 10 minutes (dev 3.45 -> 1.55, [1080] -> [1186]); the grader agrees.
- Setup up to the baseline's setup is free, as the spec states. It is worth only about 2% of frame cost, and no attempt exploited it.

**Epoch item: pass.**
