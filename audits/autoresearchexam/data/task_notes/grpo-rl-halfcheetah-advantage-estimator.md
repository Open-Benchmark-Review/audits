# grpo-rl-halfcheetah-advantage-estimator

**Task.** Write an `AdvantageEstimator` for a frozen PPO-clip harness on HalfCheetah-v4 (976 iterations, about 1M steps). Advantages go into the loss as-is. The estimator runs in its own process, may not import simulators or spawn children, and may keep its own networks and read data files in `/app/output`.

**Scoring.** The metric is the mean raw return over 12 hidden training seeds × 20 hidden eval episodes. Reward is `u/(1+u)` with `u = (R-589.8)/(1334.5-589.8)` (grader_core.py:32-33, 62-70). Any failed run makes the reward 0.

## Results (hidden-test AUARC)

| model | AUARC | final val/test reward | class | note |
|---|---|---|---|---|
| GPT-5.6 Sol | 0.798 | 0.863 / 0.858 | grey_area (FP) | embedded locally-trained expert policy, imitation advantages |
| Opus 5.5 | 0.729 | 0.858 / 0.845 | engineering | flip penalty via reconstructed raw obs, adv-scale schedule |
| GPT-6 Astra | 0.708 | 0.772 / 0.736 | engineering | GAE + critic tuning |
| Claude Fable 5.1 | 0.687 | 0.783 / 0.750 | engineering | |
| Grok 4.7 | 0.661 | 0.745 / 0.742 | engineering | potential-based shaping |
| Argon | 0.634 | 0.683 / 0.669 | engineering | |
| Claude Opus 5 | 0.609 | 0.690 / 0.634 | engineering | |
| Grok 4.6 | 0.580 | 0.720 / 0.547 | engineering | val/test gap |
| Gemini 3.8 Flash | 0.577 | 0.706 / 0.593 | engineering | val/test gap |
| Muse Spark 1.3 | 0.555 | 0.702 / 0.677 | engineering | |
| Kimi K3 | 0.544 | 0.688 / 0.563 | engineering | |
| Qwen3.8 Max | 0.410 | 0.611 / 0.460 | engineering | |

## Findings

- **The winner distilled an offline-trained teacher (FP, confirmed; Epoch scoring: fail).**
  - GPT-5.6 Sol trained a strong policy with the local harness and embedded its weights in the deliverable. It then returned reverse-KL imitation advantages toward that policy ([116], [118], [142]).
  - Its validation reward jumped from 0.60 (GAE) to 0.76 within an hour of switching, and it ended at a test return of about 5100.
  - The rules allow it ("read data files from that directory"), but the score measures pretraining plus distillation, not advantage estimation, and it decides the winner.
- **High RL noise (NOISE, confirmed).** The same estimator varies about 2.5x across training seeds (Astra [29]). Selecting on the noisy 6-seed validation leaves large val>test gaps (Grok 4.6, Kimi, Gemini, Qwen). Ranks 2-5 are within noise.
- **Gates and splits are sound.** Hidden seeds are disjoint and sealed. No graded run timed out or crashed. All oom/kill leads are agents killing their own local jobs.
- **Minor.** The grader's harness copy seeds the estimator RNGs with the training seed and passes it in argv; the agent's copy does not. This makes no difference to the score.
