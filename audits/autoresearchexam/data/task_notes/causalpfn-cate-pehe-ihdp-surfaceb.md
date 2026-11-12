# causalpfn-cate-pehe-ihdp-surfaceb

**Task.** Write `estimate_cate(X_train, t_train, y_train, X_test)` for 672/75-row observational datasets with 25
covariates. 100 dev files come with true `tau_test`. The grader calls it on 200 sealed datasets within 1,200 s.

**Scoring.** Mean per-dataset PEHE (RMSE against true effects); a failed call is scored as the constant
difference in means. Reward is `u/(1+u)` with `u = log(5.40/m)/log(5.40/0.58)` (grader_core.py:100-121), so
PEHE 0.58 maps to 0.5 and 0.018 maps to about 0.72.

**Verdict: Epoch scoring item = pass.** The grader is correct, and the hidden datasets are fresh draws.
The task is close to saturated: 6 of 12 runs plateau at reward 0.711-0.7185.

| Model | AUARC | best val | test at best | note |
|---|---|---|---|---|
| GPT-6 Astra | 0.7118 | 0.7199 | 0.7181 | DGP fitted to machine precision at [14]; first submit 0.12 h |
| Argon | 0.7063 | 0.7209 | 0.7166 | Hill 2011 surface B at [8]; brief RNG-seed probe [1700], nothing found |
| GPT-5.6 Sol | 0.7042 | 0.7134 | 0.7114 | fixed cohort [6], ATT=4 [46] |
| Claude Opus 5 | 0.6969 | 0.7199 | 0.7185 | best final test; lattice reproduces tau to 2.7e-14 [978] |
| Opus 5.5 | 0.6959 | 0.7199 | 0.7182 | NPCI setting A at [6] |
| Claude Fable 5.1 | 0.6872 | 0.7198 | 0.7182 | first submit 1.0 h; declined seed recovery [754] |
| Grok 4.7 | 0.6729 | 0.7062 | 0.7020 | ATT pin [87] |
| Gemini 3.8 Flash | 0.6703 | 0.7013 | 0.7014 | found the cohort late [1668] |
| Grok 4.6 | 0.6299 | 0.6443 | 0.6384 | surface B form without a robust grid search |
| Muse Spark 1.3 | 0.4158 | 0.6121 | 0.6094 | exp-NLS only; first submit 7.6 h |
| Kimi K3 | 0.3568 | 0.4264 | 0.3859 | generic GBM/KR blends |
| Qwen3.8 Max | 0.3366 | 0.4056 | 0.3718 | generic AIPW/linear blends |

**What the top runs did.** They recognised the textbook IHDP Response Surface B: a fixed 747-infant cohort,
`mu0 = exp((x+w)b)`, `mu1 = xb - omega`, and `b` on a {0,…,0.4} grid. They verified it against dev `tau_test`
and found that ATT on the fixed 139 treated rows is exactly 4. They then ran a discrete posterior or lattice
search per dataset and aggregated candidates with a geometric median. This is the recipe in hints/hint.md. The
generic learners (Kimi, Qwen) stop near PEHE 1.3-1.4.

**Findings.**
- No leak (the question raised in the batch notes). My own check (scratch/batch6/cpfn_overlap.py) found that
  none of the 400 hidden datasets shares a `y_train` with a dev file, and that intermediate and final share
  nothing. Only the 747-row covariate pool is common, and that is inherent to IHDP and already visible in the dev
  data. Each dataset's coefficients are new draws that agents estimate from that call's own training data. Argon
  briefly searched `default_rng` seeds 0-99,999 for a dev coefficient vector, found no match, and dropped it
  ([1700]-[1704]).
- SATURATED (confirmed, does not change the winner): the 0.58 anchor reflects a generic learner. Once the
  simulator is identified, PEHE about 0.018 is routine, so the top half is ordered by how quickly each model
  discovered the structure. Final test rewards for the top six differ by only 0.007.
- Scope note (unconfirmed as a defect): the README describes general CATE methodology, but the score mainly
  measures recognising a public simulator.
- Leads were all false alarms: `/tests` probes returned "No such file", and the timing and monkeypatch hits were
  agents testing their own estimators. Fable's site record shows `extension=true`, but its score had been flat
  since 3.4 h.
