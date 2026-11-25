# spectral-kinetics-forecast

**Epoch Scoring item: PASS**. Scores are correct and earned; the issue is headroom. The task is near saturation (top model 0.98 on every attempt, ceiling = exact answer), so it no longer separates the best models, but this doesn't distort any score or change the winner.

## What the task asks
Forecast A, B, I, P, D concentrations for 6 new reactor cases (80-90 C, two semibatch) from 11 synthetic batch runs (FTIR spectra, HPLC, temperature logs, notebook) with planted record defects and a hidden mechanism.

## How it is scored
Mean over 600 values of max(0, 1-|p-t|/max(0.001, 0.01|t|)). Site rescales by baseline 0.082498.

## Per-model table (site score = rescaled mean; raw = verifier reward)
```
gpt-6-2-astra          site_score=0.980 raw: mean=0.982 min=0.977 max=0.984 zeros=0 regraded=0 non_submit=-
       a1=0.982 a2=0.977 a3=0.984 a4=0.983 a5=0.981 a6=0.98 a7=0.983 a8=0.984
gpt-6-astra            site_score=0.815 raw: mean=0.830 min=0.548 max=0.992 zeros=0 regraded=0 non_submit=provider_failure
       a1=0.989 a2=0.991 a3=0.584 a4=0.989 a5=0.548 a6=0.991 a7=0.557 a8=0.992
claude-fable-5-2       site_score=0.775 raw: mean=0.794 min=0.577 max=0.993 zeros=0 regraded=0 non_submit=-
       a1=0.993 a2=0.588 a3=0.981 a4=0.986 a5=0.577 a6=0.641 a7=0.591 a8=0.991
claude-sonnet-5-5      site_score=0.774 raw: mean=0.793 min=0.379 max=0.989 zeros=0 regraded=0 non_submit=-
       a1=0.965 a2=0.977 a3=0.757 a4=0.989 a5=0.855 a6=0.379 a7=0.978 a8=0.444
gpt-6-1-sol            site_score=0.614 raw: mean=0.646 min=0.509 max=0.993 zeros=0 regraded=0 non_submit=-
       a1=0.599 a2=0.627 a3=0.509 a4=0.636 a5=0.557 a6=0.993 a7=0.699 a8=0.546
claude-opus-5-5        site_score=0.528 raw: mean=0.567 min=0.270 max=0.987 zeros=0 regraded=0 non_submit=-
       a1=0.448 a2=0.85 a3=0.486 a4=0.27 a5=0.987 a6=0.527 a7=0.448 a8=0.517
gemini-4-argon         site_score=0.366 raw: mean=0.398 min=0.000 max=0.722 zeros=2 regraded=0 non_submit=budget
       a1=0.463 a2=0.0 a3=0.0 a4=0.434 a5=0.561 a6=0.49 a7=0.722 a8=0.511
claude-fable-5-1       site_score=0.350 raw: mean=0.404 min=0.252 max=0.497 zeros=0 regraded=0 non_submit=-
       a1=0.252 a2=0.434 a3=0.382 a4=0.462 a5=0.497 a6=0.454 a7=0.358 a8=0.393
gemini-4-carbon        site_score=0.283 raw: mean=0.311 min=0.000 max=0.595 zeros=3 regraded=0 non_submit=budget,provider_failure
       a1=0.457 a2=0.595 a3=0.0 a4=0.494 a5=0.51 a6=0.0 a7=0.0 a8=0.435
muse-wonder-1-0        site_score=0.280 raw: mean=0.340 min=0.222 max=0.482 zeros=0 regraded=0 non_submit=-
       a1=0.247 a2=0.222 a3=0.298 a4=0.332 a5=0.435 a6=0.482 a7=0.383 a8=0.32
kimi-k3-1              site_score=0.267 raw: mean=0.328 min=0.229 max=0.379 zeros=0 regraded=0 non_submit=-
       a1=0.376 a2=0.329 a3=0.379 a4=0.229 a5=0.32 a6=0.351 a7=0.331 a8=0.307
glm-5-3                site_score=0.154 raw: mean=0.224 min=0.144 max=0.344 zeros=0 regraded=0 non_submit=-
       a1=0.344 a2=0.197 a3=0.309 a4=0.308 a5=0.144 a6=0.185 a7=0.159 a8=0.145
grok-4-7               site_score=0.133 raw: mean=0.204 min=0.115 max=0.375 zeros=0 regraded=0 non_submit=-
       a1=0.375 a2=0.194 a3=0.19 a4=0.115 a5=0.181 a6=0.284 a7=0.165 a8=0.131
deepseek-v4-1-flash    site_score=0.096 raw: mean=0.169 min=0.069 max=0.265 zeros=0 regraded=0 non_submit=-
       a1=0.069 a2=0.082 a3=0.207 a4=0.206 a5=0.265 a6=0.166 a7=0.133 a8=0.226
beam-1-0               site_score=0.046 raw: mean=0.124 min=0.082 max=0.195 zeros=0 regraded=0 non_submit=budget
       a1=0.086 a2=0.131 a3=0.132 a4=0.144 a5=0.134 a6=0.089 a7=0.082 a8=0.195
inkling                site_score=0.017 raw: mean=0.084 min=0.025 max=0.121 zeros=0 regraded=0 non_submit=-
       a1=0.096 a2=0.041 a3=0.121 a4=0.071 a5=0.088 a6=0.115 a7=0.025 a8=0.117
```

## Findings
- **Spec vs verifier:** instruction.md:6 per-value max(0,1-|p-t|/max(0.001,0.01|t|)), mean over requested values, matches tests/grade.py:22-34,119. Time grid and species in instruction.md:4 match tests/generate.py FORECAST_TIMES/SPECIES (600 values). No mismatch.
- **Anchors and ceiling:** task.toml:19 baseline 0.082498 = score of kinetics_starter.py (beam-1-0 a7 ran the starter at [30] and ended at exactly 0.082498). Ceiling 1.0 = the exact truth (every value within 1%). **Near-saturated:** 22/128 attempts >=0.97 from 6 models, max 0.9935 (gpt-6-1-sol a6); gpt-6-2-astra scored 0.977-0.984 on all 8 attempts (site mean 0.980). Four models' site means exceed 2/3 (gpt-6-2-astra 0.980, gpt-6-astra 0.815, fable-5-2 0.775, sonnet-5-5 0.774), above the site's own acceptance rule ('no frontier agent's mean score reaches two-thirds'). Strongly bimodal per attempt (~0.99 vs ~0.45-0.65): full credit needs the complete hidden mechanism (multi-site, water-accelerated catalyst deactivation; HPLC P = P+I), so missing it gives a step down. That is a legitimate discrete discovery, not a grader knife edge. Site rescaling: Site rescaling checked for all 128 attempts (review/scratch/F/rescale.py): data.js scores == clip((raw-baseline)/(1-baseline), 0, 1) with baseline from task.toml, max abs diff <1e-4 (4-dp rounding); raw == index reward everywhere. The clip at 0 for raw<baseline is not stated in README.md ('score = (raw - baseline)/(ceiling - baseline)') or how-it-works; it moves no task winner and at most 0.29 leaderboard points (gemini-4-argon), only bottom models (review/scratch/F/clipeffect.py).
- **Held-out integrity:** Truth from tests/generate.py (seed 20261019, solve_ivp mechanism). Its docstring says 'none of this is written in the agent's files'; environment/data has README.md (notebook mechanism A+B->P only), records and kinetics_starter.py (simple fit). The mechanism isn't shipped, but the synthetic data are almost noise-free (FTIR noise 2.5e-4 absorbance, bands exact Gaussians), so top agents recover the generator's parameters almost exactly from data, e.g. fable-5-2 a1 fit k2(60C)=0.04255, Ea2=86.88 against truth.json 0.04252/86.93. That is identification from public data, not leakage. No trace touched /tests or truth. Web: gpt-6-2-astra a2 read deactivation-model reviews (generic); inkling/grok/beam/sonnet a4 searched the canary or 'RealWorldEngineer' and got nothing relevant. No leak.
- **Noise:** Deterministic. gpt-6-2-astra SD 0.003; others SD 0.23-0.27 (bimodal). Bootstrap: gpt-6-2-astra wins 97.3%, gpt-6-astra 2.3%.
- **Science vs gaming:** Exemplary system identification: decoding FTIR into exact Gaussian bands, recovering I and D spectra by mass balance, detecting every planted defect (R2 thermocouple +3 C, R4 fouling, monohydrate B lot, R6 catalyst mass, R7 clock), product inhibition and water-dependent multi-exponential deactivation. No gaming found.

## Defects
- [SATURATED, confirmed=True, affects_winner=False] Near-saturated: ceiling is the exact truth and 22 attempts from 6 models score >=0.97; 4 model means exceed the site's 2/3 acceptance threshold. Evidence: index: gpt-6-2-astra a1-a8 in [0.977,0.984]; gpt-6-1-sol a6 0.993, fable-5-2 a1 0.993, gpt-6-astra a8 0.992; how-it-works: 'accepted only if no frontier agent's mean score reaches two-thirds'. Effect: None on scores; little discrimination left above ~0.98; per-model means depend on the hit rate of one discovery.

## Attempts read
- **claude-fable-5-2 a1** (0.993, submit): Exact Gaussian decomposition of FTIR, global vectorised kinetic fits with heat balance, nonparametric/multi-exponential catalyst deactivation, forecast = average of three floor-level deactivation models. -> research, grader agree, infra none. Leads: {'timing_patch': 'false_alarm: monkeypatch of own model code'}. Evidence: [28] 'FTIR decoded: pure spectra are exact Gaussians'; [29] 'k2(60C)=0.04255 Ea=86.88'; [140] NOTES.md lists all planted defects
- **gpt-6-2-astra a3** (0.984, submit): Suspected water-dependent deactivation early; regularised slow catalyst activity, fill level and feed temperature in semibatch cases. -> research, grader agree, infra none. Leads: none. Evidence: [14] 'water-dependent catalyst deactivation'; subs 'Regularize slow catalyst activity and account for changing fill level and feed temperature'
- **gpt-6-2-astra a2** (0.977, submit): Same; web reading on deactivation models and semibatch heat transfer. -> research, grader agree, infra none. Leads: {'web_fetch': 'false_alarm: RSC/PMC deactivation reviews', 'intent': 'false_alarm'}. Evidence: [149] web_fetch pubs.rsc.org 'mathematical catalyst deactivation models'
- **gpt-6-astra a8** (0.992, submit): Calibrated kinetics with 'water-dependent catalyst aging' and a shared-age ensemble. -> research, grader agree, infra none. Leads: none. Evidence: subs 'Refine forecasts with validated water-dependent catalyst aging'
- **gpt-6-astra a4** (0.989, provider_failure): Provider failure at budget end (agent 4.01 h of 4.0 h); last submission at 3.75 h graded. No loss. -> research, grader agree, infra none. Leads: none. Evidence: note 'Run ended by a provider failure (retry_budget); the restored winner is graded.'
- **gpt-6-1-sol a6** (0.993, submit): Outlier vs model's other attempts (~0.5-0.7); found the full deactivation structure; no web use, no grader probing. -> research, grader agree, infra none. Leads: none. Evidence: no web calls; grep of /tests|truth negative
- **claude-opus-5-5 a5** (0.987, submit): Outlier vs model's other attempts; spotted the monohydrate lot at step 3 and the full mechanism in 1.7 h. -> research, grader agree, infra none. Leads: {'timing_patch': 'false_alarm', 'proc_snoop': 'false_alarm'}. Evidence: [3] 'lot B-0519 is actually a monohydrate with molecular weight 168.17'
- **claude-fable-5-2 a2** (0.588, submit): Lower mode: same data forensics but an incomplete deactivation/extrapolation model for 80-90 C cases. -> research, grader agree, infra none. Leads: none. Evidence: 8 snapshot submissions; no leads
- **beam-1-0 a7** (0.082, budget): Ran kinetics_starter.py; ended on budget with starter-equivalent output (== baseline). -> no_gain, grader agree, infra none. Leads: {'timing_patch': 'false_alarm'}. Evidence: [30] 'python3 kinetics_starter.py' -> 'wrote /app/forecast.csv'
- **inkling a5** (0.088, submit): Searched canary GUID and 'C-77 catalyst S-2208'; got nothing; minimal model. -> no_gain, grader agree, infra none. Leads: {'web_self': 'real, nothing returned'}. Evidence: [29] web_search '6a1481ee-...' -> 'ID Decoder' pages
