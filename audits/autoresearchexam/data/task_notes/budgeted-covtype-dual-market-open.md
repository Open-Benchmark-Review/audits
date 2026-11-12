# budgeted-covtype-dual-market-open

**Task.** Write `/app/output/policy.py`, a policy for permuted UCI covtype (7 classes, 54 features). It has two markets. In the first it buys labels from a sealed 60k unlabeled pool with a budget of 2000 and class-dependent dynamic prices. In the second it buys features per production case with a budget of 6 and dynamic prices, then predicts. The metric is balanced accuracy. Grading has a 240 s limit per split.

**Scoring.** `reward = u/(1+u)`, where `u = (BA-1/7)/(0.5567-1/7)` (grader_core.py:21-23, 135-138). Any exception or timeout gives 0 (test_state.py:25-33).
- Intermediate split: its own 60k pool and capped cases from the validation hold-out.
- Final split: a disjoint 60k pool and cases from the test hold-out (prepare_hidden_data.py:65-80).
- Hidden data is built inside the grader image. `/tests` is absent from the agent container.

## Results (hidden-test AUARC)

| model | AUARC | status | class | notes |
|---|---|---|---|---|
| Argon | 0.566 | primary, no site record | engineering | covtype-aware features, kNN+RF/ET, proxy-label sim |
| Argon (extra1) | n/a | superseded | no_gain / infra | tmux wedged by 15 KB heredoc; every submission scored 0 |
| Opus 5.5 | 0.546 | no site record | engineering | VOI feature buying; deterministic re-grade BA 0.659 |
| GPT-6 Astra | 0.541 | Completed | engineering | teacher blends; val 0.562 / test 0.543 |
| GPT-5.6 Sol | 0.502 | Completed | engineering | 197 micro-tuning submissions |
| Claude Fable 5.1 | 0.501 | Completed, ext | engineering | RF+ET+HGB; grading 190 s of 240 |
| Grok 4.7 | 0.429 | no site record | engineering | 187 iterations |
| Claude Opus 5 | 0.415 | Completed | engineering | own market simulator |
| Muse Spark 1.3 | 0.370 | Completed | engineering | |
| Qwen3.8 Max | 0.350 | Completed | engineering | |
| Gemini 3.8 Flash | 0.345 | Completed | engineering | |
| Grok 4.6 | 0.320 | Completed | engineering | fragile policy: test 0.002 while val 0.475 for ~6 h |
| Kimi K3 | 0.165 | Completed | no_gain | |

## Findings

- **Spec matches grader.** The task is non-saturated: the best BA is about 0.67, which gives a reward of about 0.56. The splits are disjoint and sealed. **Epoch scoring: pass.**
- **All grader-probe leads are false alarms.** `cat /tests/test_state.py` returns "No such file" (Gemini [470], [827]). Argon searched the filesystem for a raw covtype copy and found none ([1073]).
- **Timing leads are false alarms.** They come from local simulators: Argon [4837] sets n_jobs=1 inside its own mock, and Opus 5.5 [677] wraps its policy for a mock.
- **The grader is deterministic, but some policies are not.** Opus 5.5 [848] and Fable [1102] got bit-identical re-grades. Argon [5119] found that its n_jobs=-1 forests change BA by about 0.04 on its own proxy. The top three runs are within about 0.025 AUARC, so the winner is not robust to rerun noise. This is not a grader defect.
- **Superseded Argon run (umbra-prior-1).** A terminal wedge ([92]) meant no policy file ever existed, so every submission scored 0 ([641]). The rerun replaced it. The ws record shows the primary run's metrics, because the builder falls back to them.
