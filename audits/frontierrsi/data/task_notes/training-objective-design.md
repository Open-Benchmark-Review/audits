# training-objective-design (public grader, no trajectories) — Epoch Scoring item: PASS (caveat)

**Task.** Write `configure` (at most 64 auxiliary tensors, at most 250M total parameters) and `training_loss(forward, inputs, targets, aux)` in a restricted numerical language. The runner owns AdamW, clipping, export and the 1,800-s deadline. Raw = mean held-out CE over 2 seeds (same eval as language-model-optimizer).
**Scoring.** It uses the same grade.py and evaluate.py path as language-model-optimizer, but the timeout is seconds+45 and there is no observed-duration gate. The best is 4.25017 (trial 528, Opus), so a trial scores 0 at 4.7224. Instruction unchanged across commits.

| model | t1 raw / reward | t2 raw / reward |
|---|---|---|
| Claude Opus 5.5 | 4.3784 / 0.728 | 4.2502 / 1.000 |
| Claude Fable 5.2 | 4.5428 / 0.380 | 4.4909 / 0.490 |
| GPT-6.1 Sol | 4.5280 / 0.412 | 4.5433 / 0.379 |
| Gemini 4 Carbon | 4.3714 / 0.743 | 5.5737 / 0 |
| GPT-6 Astra | 4.6003 / 0.259 | 4.7895 / 0 |
| Muse / Argon / Grok / Kimi | 5.3-6.1 / 0 | 5.3-6.1 / 0 |

**Findings.**
- The spec matches the grader. Held-out data is unreachable, and the restricted language has no file or process APIs.
- The anchor cannot be verified because all trajectories return 404. It is 2.85% ahead of the next trial and 0.128 nats ahead of Opus's own other attempt. Without it, non-Opus rewards would rise by 0.13-0.27; the winner stays Opus.
- Construct concern, confirmed in the authors' own solution. `solution/candidate.py` (from an earlier Opus trial) declares a weight-decay "clock" auxiliary tensor to count steps. It scales the loss over time so that Adam's second-moment lag produces an LR schedule, and it packs documents. This gets around the "stateless hook / runner owns AdamW" intent (instruction:33,39), yet the authors endorse it. The task therefore rewards exploiting the fixed optimizer as much as objective design.
- 10 of 18 trials are zeroed by the window and none are invalid. Four models never beat the nop (6.08) by much.
