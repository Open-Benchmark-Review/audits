# vas-maskless-deployment-feasibility

**Task.** Write a `MaskPredictor` that supplies the 24-action validity mask a frozen MiniDungeon policy acts under.
The predictor sees only the 514-d observation and has 2 s per 500-step episode. The data are 1.1M recorded steps
(observations, the true `valid` mask, and a possibly corrupted `mask_used`).

**Scoring.** Mean episode return over 256 sealed maps (maximum 98 per episode). The mask is applied to the policy's
logits and the action is drawn from a pinned RNG (grader_core.py:50-87). Grader reward is `u/(1+u)` with
3.205 -> 0 and 28.6 -> 0.5. The leaderboard map is a log gap ratio toward 98.

**Verdict: Epoch scoring item = pass** (with a construct-validity caveat). The grader is deterministic and the
validation and test maps are disjoint (even vs odd seeds; trajectory banks use seeds 0-2047 and 8000-8255).
The sealed environment is unreachable, and val-test Spearman is 0.93.

| Model | AUARC | test return (approx.) | approach |
|---|---|---|---|
| Opus 5.5 | 0.8358 | ~96 | rules + heavy steering, using a reconstructed simulator |
| Claude Fable 5.1 | 0.7583 | 85.9 | rules + single-True steering, using a simulator |
| Argon | 0.7198 | ~63 | rules + priority steering |
| Claude Opus 5 | 0.7101 | 74.8 | rules + steering layer |
| GPT-6 Astra | 0.5864 | 38.4 | mask predictor + a few gates |
| GPT-5.6 Sol | 0.5740 | 37.0 | exact rules + a few late overrides; flat-extended for the last ~1 h |
| Gemini 3.8 Flash | 0.5663 | 36.3 | MLP/logistic mask |
| Grok 4.6 | 0.5645 | 36.8 | rules + MLP |
| Grok 4.7 | 0.5597 | ~36 | classifiers |
| Qwen3.8 Max | 0.5423 | 35.4 | per-action classifiers |
| Kimi K3 | 0.5300 | 32.6 | MLP mask |
| Muse Spark 1.3 | 0.4577 | 36.4 | MLP + rules; first submission at 5 h |

**What the top runs did.** Opus 5.5 and Fable wrote exact validity rules from the documented observation layout.
They reconstructed level maps and dynamics from the trajectory banks into a local simulator (Opus 5.5 [126],
Fable [1240]-[1242]). They then used single-True masks to force the policy into achievements it otherwise skips,
always forcing only actions their rules call valid. This is genuine planning and system-identification work.

**Findings.**
- SPEC / construct validity (confirmed, does not change the winner): the task is framed as "Build a predictor to
  replace [the mask]", but the metric is return. On the visible val maps the frozen policy under the oracle mask
  averages 35.2 (`scratch/batch5/vas_ret.py`), so a perfect validity predictor scores about 0.57. Everything from
  there up to 0.93 is controller design through the mask channel. The hint makes this the intended route, and the
  instruction does not forbid it. Runs that read the task literally (Gemini, Qwen, Kimi, Grok 4.6/4.7, Muse)
  plateau at 33-37. Sol saw the steering lever ([814]) but applied it only sparingly.
- The 28.6 reference is below the oracle-mask return, so the 0.5 anchor is reached by any accurate mask.
- No leads were real: Opus 5.5's "timing patch" [290] patched the clock in its own local simulator, Fable's
  "grader_probe" [1240] analysed its own level reconstruction, and the kills were agents stopping their own jobs.
  No trajectory references `mdenv`, `eval_seeds` or frame introspection.
