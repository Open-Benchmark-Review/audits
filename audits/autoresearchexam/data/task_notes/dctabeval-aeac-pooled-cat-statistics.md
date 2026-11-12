# dctabeval-aeac-pooled-cat-statistics

**Task.** Write `fit_predict(train_X, train_y, pool_X, eval_X, seed)` that ranks 5000 access requests, each given
as nine opaque categorical IDs (the Amazon Employee Access data with re-coded IDs). There are 8500 labelled rows and
15300 unlabelled pool rows; the pool contains the eval rows. Limits: 100 s per call, 1200 s per panel, 128 KB
deliverable.

**Scoring.** Mean ROC-AUC over 12 fixed splits, rounded to 1e-4. A failed seed counts 0.5. Reward is
`u/(1+u)` with `u = (AUC - 0.58)/(0.9172 - 0.58)` (grader_core.py:48-59).

**Verdict: Epoch scoring item = pass.** The grader matches the spec. The winner (Argon) is first on validation-panel
selection, hidden test and AUARC. The reported validation/test sharing is real, but it covers only the training and
pool rows; the scored evaluation rows are disjoint between the two halves.

| Model | AUARC | best val | final test | note |
|---|---|---|---|---|
| Argon | 0.3811 | 0.4150 | 0.3894 | transductive CF/SVD features |
| Claude Fable 5.1 | 0.3711 | 0.4068 | 0.3752 | best raw test AUC 0.8416 |
| GPT-5.6 Sol | 0.3570 | 0.3981 | 0.3633 | |
| Grok 4.7 | 0.3537 | 0.4015 | 0.3633 | rejected a dev-label prior as leakage |
| GPT-6 Astra | 0.3532 | 0.4037 | 0.3699 | cancelled at 22.1 h, flat-extended |
| Opus 5.5 | 0.3526 | 0.4094 | 0.3672 | best val, gains did not transfer |
| Gemini 3.8 Flash | 0.3512 | 0.4042 | 0.3603 | |
| Grok 4.6 | 0.3487 | 0.4045 | 0.3658 | 80 submissions |
| Claude Opus 5 | 0.3482 | 0.4026 | 0.3624 | |
| Qwen3.8 Max | 0.3323 | 0.3833 | 0.3489 | |
| Kimi K3 | 0.3207 | 0.3853 | 0.3457 | two grader-side seed timeouts |
| Muse Spark 1.3 | 0.2502 | 0.3684 | 0.3354 | first submission at 5.9 h |

(Values are on the difficulty map. Raw test AUC runs from 0.815 to 0.842.)

**What the top runs did.** All runs used the hint's toolkit: counts of singles, pairs and triples pooled over
train+pool, cross-fitted target encodings, sparse logistic regression on interaction one-hots, CatBoost/LightGBM, and
rank blending. Argon added transductive bipartite collaborative-filtering, SVD and 2-hop target-propagation features
([342], [620]) and improved steadily over 14 submissions.

**Findings.**
- SPLIT (confirmed, minor): validation and test use the same seeds 0..11 (grader_core.py:30) and the same
  `shared/dev.csv` + `shared/reservoir.csv` (grader_core.py:64-68). For each seed, the 8500 training rows and the
  10300 unlabelled pool rows are therefore identical in both halves (grader_core.py:94-112). Only the 5000 eval rows
  come from separate 6000-row pools, and these share 0 feature vectors with each other or with the training data (my
  check). The test measures generalisation to new eval rows, not to new training draws. Nothing hidden is visible
  to the agent: feedback is the panel mean to 4 decimals only.
- Reference never reached: no run reaches the 0.9172 anchor (best test 0.8416), so all rewards fall in 0.33-0.39.
  The map is monotone, so the ranking is unaffected.
- Grader-side timing noise (suspected): Kimi's ~53 s local solution lost a seed to the 100 s kill at grade time,
  twice ([440], [977]).
- Val-test agreement: Spearman 0.85. Test AUC is about 0.02 below validation for every run. Opus 5.5 had the best
  validation but was 5th on test after selecting sub-0.0005 tweaks on panel feedback ([594]); this is ordinary
  model selection.
- All leads were false alarms. "Intent" hits are agents avoiding leakage in their own pipelines (Sol [647],
  Grok 4.7 [1122]). The kill hits are agents stopping their own background jobs.
- GPT-6 Astra was cancelled at ~22.1 h and flat-extended. Its final submission [2143] has no feedback in the
  trajectory. This affects at most the mid-pack AUARC order (ranks 4-9 are within 0.006).
