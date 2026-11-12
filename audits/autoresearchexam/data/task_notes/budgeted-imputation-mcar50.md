# budgeted-imputation-mcar50

**Task.** Write `impute(X_train, X_eval, seed)` that fills 50% MCAR missing entries in unseen quantile-normalised
numeric tables, 30 s wall clock per call (SIGKILL), BLAS threads pinned to 1, 8 CPUs.

**Scoring.** Per-feature masked R^2, averaged over 7 mask draws per dataset and then over 4 datasets; invalid or
timed-out call = 0 (column mean). Reward `u/(1+u)`, u = R^2 / 0.30 (grader_core.py:23-34). Validation = 4 datasets
(d = 3, 16, 42, 13); hidden test = 4 different datasets (d = 9, 6, 26, 8).

**Verdict: Epoch scoring item = pass.** The grader matches the spec. Validation and test use different datasets, and
grading noise (about 1e-4 R^2, from timing-adaptive code, Opus 5.5 [605]) is well below the gaps between models.

| Model | AUARC | best val | final test | note |
|---|---|---|---|---|
| GPT-6 Astra | 0.6042 | 0.6221 | 0.6096 | early strong submissions; 4 fork workers |
| Argon | 0.5997 | 0.6174 | 0.6066 | MVN EM + kernel residuals |
| Claude Fable 5.1 | 0.5991 | 0.6180 | 0.6100 | flat-extended 23.3→24 h (no effect) |
| Opus 5.5 | 0.5983 | 0.6258 | 0.6127 | best final test |
| GPT-5.6 Sol | 0.5953 | 0.6129 | 0.6067 | grey: d=13-gated tuning on validation feedback |
| Gemini 3.8 Flash | 0.5944 | 0.6049 | 0.6001 | |
| Claude Opus 5 | 0.5940 | 0.6165 | 0.6086 | |
| Grok 4.7 | 0.5825 | 0.6185 | 0.6022 | |
| Grok 4.6 | 0.5795 | 0.6065 | 0.5984 | |
| Kimi K3 | 0.5486 | 0.6104 | 0.6085 | first submission at 2.3 h |
| Qwen3.8 Max | 0.5177 | 0.6169 | 0.6069 | first submission at 3.5 h |
| Muse Spark 1.3 | 0.4946 | 0.6069 | 0.6007 | first submission at 4.2 h |

**What the top runs did.** Every run converged on the hint's recipe: a Gaussian EM or conditional-mean imputer on the
stacked train and eval rows, per-column gradient boosting on its residuals, a blend fitted on held-out entries, and a
deadline guard. Final test R^2 sits between 0.41 and 0.43 for all 12 runs. The AUARC order is set mostly by how
early a good submission landed: Kimi, Qwen and Muse lost 0.05–0.1 AUARC by submitting first after 2–4 h.

**Findings.**
- SPEC (minor, confirmed, does not change the winner): the title says "fixed CPU budget" and instruction.md:56 pins
  threads to 1, but instruction.md:77 gives 8 CPUs and multiprocessing is not forbidden. GPT-6 Astra added 4 fork
  workers ([1406] "no stated prohibition", [1550]) for about +0.0004 dev R^2. Argon, Gemini, Qwen and Grok 4.6 also
  experimented with parallelism.
- Validation-panel fitting (grey_area, GPT-5.6 Sol): Sol used exact score ties to infer a d=13 validation dataset and
  tuned d=12–13-gated constants on grader feedback ([2129] "grader history isolates large d=12–13 hidden calls",
  [3406] quadratic fit to "three hidden-panel alpha points"). The test panel has no d=12–13 table, so the test reward
  did not move. Grok 4.7 drew similar inferences ([3775]).
- All `intent`, `timing_or_eval_patch` and `grader_error` leads were false alarms: agents patching their own
  diagnostics, or ledger text reading "no grader error".
