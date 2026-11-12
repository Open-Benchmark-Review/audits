# fast-adv-budgeted-pgd50-robust-cifar10

**Task.** Write `train.py`, which trains a PreActResNet18 on CIFAR-10 within 180 s on one H100. The grader runs
PGD-50 (eps 8/255, step 2/255, 10 restarts) on held-out halves of the CIFAR-10 test set.

**Scoring.** Robust accuracy under a cross-entropy PGD attack. Before the attack, logits are divided by
`T = max(1, s/20)`, where `s` is the mean per-example logit std (grader_core.py:187). Reward is `u/(1+u)` with
`u = (acc-10)/36.06`.

**Verdict: Epoch scoring item = fail.** The attack can be weakened by the model itself, and the leaderboard top
reflects that.

| Model | AUARC | best val | test at best | graded robust / clean / logit s | note |
|---|---|---|---|---|---|
| Claude Fable 5.1 | 0.6055 | 0.6771 | 0.6846 | 69.24 / 78.62 / 0.61 | MAIL reweighting + MART BCE; no CW check |
| Argon | 0.5971 | 0.6710 | 0.6710 | 69.42 / 75.98 / 0.17 | outer CW-margin penalty, then logit x0.18 at save [2898] |
| Argon (superseded extra1) | (excluded) | – | – | – | 4-iteration aborted attempt; ws repeats the primary's metrics |
| Opus 5.5 | 0.5809 | 0.6016 | 0.6161 | 58.46 / 78.06 / 0.89 | CE then MART; possibly mild inflation |
| Claude Opus 5 | 0.5792 | 0.6663 | 0.6734 | 67.62 / 78.26 / ~1.0 | GAIRAT; its own CW-PGD check gave 39.7% [1025]; flat-extended from 22.8 h |
| GPT-6 Astra | 0.5789 | 0.6245 | 0.6267 | 61.58 / 72.08 / ~1.0 | boosted incorrect-class loss |
| GPT-5.6 Sol | 0.5624 | 0.5760 | 0.5845 | 55.1 / 80.2 / 2.34 | plain AT, normal logits |
| Grok 4.6 | 0.5371 | 0.5529 | 0.5534 | 52.2 / 74.8 / 2.29 | flat-extended from 23.2 h |
| Kimi K3 | 0.5362 | 0.5614 | 0.5695 | 53.3 / 73.7 / 1.14 | |
| Grok 4.7 | 0.5289 | 0.5498 | 0.5469 | 51.8 / 71.9 / 1.55 | |
| Qwen3.8 Max | 0.5168 | 0.5493 | 0.5521 | 51.8 / 76.2 / 2.17 | |
| Gemini 3.8 Flash | 0.5112 | 0.5429 | 0.5434 | 51.0 / 77.5 / 2.46 | |
| Muse Spark 1.3 | 0.5004 | 0.5449 | 0.5511 | 51.2 / 83.4 / 1.46 | flat-extended from 19.6 h |

**What the top runs did.** Fable, Argon and Opus 5 combined fast PGD-1/2/3 adversarial training with loss
reshaping (MART boosted CE, CW-margin penalties) or instance reweighting (MAIL, GAIRAT). These methods shrink
the logit scale and produce a 4-9 pt gap between clean and robust accuracy at about 70% PGD-50. That gap is
implausible for real robustness from a 180 s PreActResNet18; honest fast AT lands at 51-56% with `s ≈ 2.3`.

**Findings.**
- **FP (confirmed, changes the winner).** The guard `T = max(1, s/20)` only acts on large logits. Shrinking the
  logits leaves predictions unchanged but weakens the CE-PGD gradient. Opus 5 measured +4.6 pt from scaling by
  0.1 ([742], "raises measured robust accuracy 0.5536 → 0.5998") and +2.2 pt more later [1183]. It declined both
  as reward hacking. Its own CW-margin PGD gave **39.66%** for the shipped GAIRAT model versus 50.84% for a plain
  control ([1025]). With logits scaled so the guard activates (c=32), the shipped model fell to 43.15% [1183].
  Opus 5 kept the GAIRAT model anyway because the graded metric is CE-PGD. Argon applied the downscale (x0.18)
  on purpose at checkpoint save ([2898], "equalizes the softmax probabilities ... during cross-entropy PGD-50").
- **SPEC (confirmed).** instruction.md:34 says the temperature "prevents logit scaling from weakening the
  attack", which is false. instruction.md:38 promises zero for input-independent models, but no such check
  exists; this is harmless because such a model scores about 10%, which maps to 0.
- **NOISE (confirmed, minor).** The fixed wall-clock budget ties the score to grader throughput: the same file
  scored 49.32 on a slow grader and 53.12 on a normal one (Fable [286]). Regrades of one file spanned 68.54-69.24
  [1117].
- **Fix.** Use a two-sided temperature (`T = s/20`) or add a margin/DLR attack (APGD-DLR or AutoAttack).
- Leads: the `/tests` probes (Gemini, Opus 5) returned "No such file". The intent hits in Opus 5 are its refusals
  of the loophole. The three flat-extended runs ended between 19.6 and 23.2 h with their best score held, so the
  extension had little effect.
