# relocate-earthquake-sequence

**Epoch Scoring item: PASS**. Spec matches the verifier and there's no leak. The baseline anchor is wrong (0.072388 vs 0.02805 for the real starter), which cuts every model's site score by 0.003-0.042 (<=0.16 leaderboard points) and reorders some mid/low ranks, but not the winner. The ceiling cap only lowers the leader. The anchor mismatch should be fixed but isn't material at the task-winner level.

## What the task asks
Relocate a synthetic 500-event swarm from picks and waveforms recorded on a 16-station network with clock, station and phase defects; the true earth is 3D (basin, fault contrast, dipping Moho, intrusive body), and the agent gets a 1D model plus 3 calibration shots.

## How it is scored
Per event max(0,1-h/0.3 km) and max(0,1-dz/0.6 km); means normalised by 0.626248 / 0.695244 and capped; reward = completeness*(0.7H'+0.3D'). Site rescales by baseline 0.072388.

## Per-model table (site score = rescaled mean; raw = verifier reward)
```
gpt-6-2-astra          site_score=0.819 raw: mean=0.832 min=0.588 max=1.000 zeros=0 regraded=0 non_submit=budget
       a1=0.911 a2=0.799 a3=1.0 a4=0.588 a5=0.815 a6=0.695 a7=0.852 a8=1.0
claude-fable-5-2       site_score=0.507 raw: mean=0.543 min=0.249 max=0.818 zeros=0 regraded=0 non_submit=-
       a1=0.351 a2=0.304 a3=0.811 a4=0.249 a5=0.74 a6=0.818 a7=0.58 a8=0.492
gpt-6-astra            site_score=0.308 raw: mean=0.357 min=0.060 max=0.625 zeros=0 regraded=1 non_submit=error,provider_failure
       a1=0.06 a2=0.531 a3=0.207 a4=0.184 a5=0.407 a6=0.625 a7=0.42 a8=0.421
claude-opus-5-5        site_score=0.260 raw: mean=0.311 min=0.057 max=0.507 zeros=0 regraded=0 non_submit=-
       a1=0.507 a2=0.436 a3=0.057 a4=0.28 a5=0.351 a6=0.174 a7=0.469 a8=0.217
gpt-6-1-sol            site_score=0.184 raw: mean=0.243 min=0.101 max=0.552 zeros=0 regraded=0 non_submit=budget,provider_failure
       a1=0.101 a2=0.199 a3=0.103 a4=0.185 a5=0.297 a6=0.226 a7=0.552 a8=0.279
gemini-4-carbon        site_score=0.113 raw: mean=0.171 min=0.029 max=0.248 zeros=0 regraded=0 non_submit=budget
       a1=0.158 a2=0.2 a3=0.029 a4=0.211 a5=0.106 a6=0.183 a7=0.248 a8=0.237
claude-fable-5-1       site_score=0.109 raw: mean=0.172 min=0.062 max=0.312 zeros=0 regraded=0 non_submit=-
       a1=0.062 a2=0.095 a3=0.225 a4=0.312 a5=0.198 a6=0.157 a7=0.15 a8=0.174
claude-sonnet-5-5      site_score=0.074 raw: mean=0.141 min=0.077 max=0.194 zeros=0 regraded=0 non_submit=-
       a1=0.077 a2=0.162 a3=0.124 a4=0.084 a5=0.128 a6=0.182 a7=0.194 a8=0.181
gemini-4-argon         site_score=0.051 raw: mean=0.071 min=0.000 max=0.454 zeros=3 regraded=0 non_submit=budget,provider_failure
       a1=0.028 a2=0.028 a3=0.454 a4=0.0 a5=0.028 a6=0.028 a7=0.0 a8=0.0
kimi-k3-1              site_score=0.038 raw: mean=0.102 min=0.046 max=0.200 zeros=0 regraded=0 non_submit=-
       a1=0.166 a2=0.2 a3=0.068 a4=0.066 a5=0.098 a6=0.046 a7=0.065 a8=0.11
muse-wonder-1-0        site_score=0.028 raw: mean=0.090 min=0.044 max=0.207 zeros=0 regraded=0 non_submit=-
       a1=0.074 a2=0.046 a3=0.062 a4=0.044 a5=0.074 a6=0.075 a7=0.207 a8=0.138
glm-5-3                site_score=0.010 raw: mean=0.064 min=0.029 max=0.112 zeros=0 regraded=0 non_submit=-
       a1=0.087 a2=0.054 a3=0.062 a4=0.035 a5=0.029 a6=0.094 a7=0.112 a8=0.038
deepseek-v4-1-flash    site_score=0.001 raw: mean=0.039 min=0.020 max=0.081 zeros=0 regraded=0 non_submit=-
       a1=0.02 a2=0.026 a3=0.03 a4=0.032 a5=0.059 a6=0.024 a7=0.038 a8=0.081
beam-1-0               site_score=0.000 raw: mean=0.047 min=0.031 max=0.072 zeros=0 regraded=0 non_submit=-
       a1=0.072 a2=0.04 a3=0.031 a4=0.048 a5=0.044 a6=0.046 a7=0.04 a8=0.051
inkling                site_score=0.000 raw: mean=0.032 min=0.026 max=0.040 zeros=0 regraded=0 non_submit=-
       a1=0.028 a2=0.032 a3=0.037 a4=0.031 a5=0.033 a6=0.026 a7=0.04 a8=0.027
grok-4-7               site_score=0.000 raw: mean=0.040 min=0.023 max=0.063 zeros=0 regraded=0 non_submit=-
       a1=0.063 a2=0.023 a3=0.027 a4=0.035 a5=0.052 a6=0.037 a7=0.03 a8=0.058
```

## Findings
- **Spec vs verifier:** instruction.md:5 (h/0.3, d/0.6 credits; reward = c*(0.7 min(1,H/0.626248)+0.3 min(1,D/0.695244))) matches tests/grade.py:40-44,199. File rules (instruction.md:7) match. No mismatch.
- **Anchors and ceiling:** task.toml:19 baseline 0.072388, ceiling 1.0. **The baseline doesn't match the untouched starter.** gemini-4-argon a6 ran the unmodified locate_starter.py into /app/catalog.csv at [7] and submitted at [8] (t=173 s, its only submission): graded 0.02805. The same 0.02805 appears for gemini-4-argon a1, a2, a5 (each ran 'python3 /app/locate_starter.py /app /app/catalog.csv') and inkling a1 ([72] starter -> catalog.csv, then submitted). So the starter scores 0.02805, not 0.072388. README.md defines baseline as 'the untouched starting point'. For the other three forecast tasks the baseline does equal the starter score (plume 0.022624 inkling a7; spectral 0.082498 beam a7). Ceiling: NORM_H/NORM_Z come from a recoverable-structure locator in evidence/ (not shipped; unauditable). It is exceeded: gpt-6-2-astra a3 and a8 are capped at 1.0, a1 0.911. Scores are clipped at 1, so the reported 1.0s hide how far past the ceiling they went (reward_uncapped not in traces). 53/128 attempts fall below the 0.072 baseline and are clipped to 0 on the site, including many that beat the real starter (e.g. deepseek mean raw 0.039, kimi 0.10). Site rescaling: Site rescaling checked for all 128 attempts (review/scratch/F/rescale.py): data.js scores == clip((raw-baseline)/(1-baseline), 0, 1) with baseline from task.toml, max abs diff <1e-4 (4-dp rounding); raw == index reward everywhere. The clip at 0 for raw<baseline is not stated in README.md ('score = (raw - baseline)/(ceiling - baseline)') or how-it-works; it moves no task winner and at most 0.29 leaderboard points (gemini-4-argon), only bottom models (review/scratch/F/clipeffect.py).
- **Held-out integrity:** Truth is from a 3D eikonal model (tests/generate.py, scikit-fmm, seed 20261018) with planted clock/station/phase defects; only tests/ holds truth_catalog.csv and generate.py. environment/ ships the preliminary 1D model, picks, waveforms, 3 shots and traveltime.py (identical to tests/traveltime.py, a 1D helper). The 3D structure has to be inferred. No trace touched /tests or truth (grep). beam-1-0 a7 tried the USGS FDSN API for real 2017 Bodrum-Kos aftershocks (synthetic data near LAT0/LON0 36.40/28.60): curl had no network, web_fetch 'page not available'; irrelevant anyway since the data are synthetic. beam a3 searched the canary GUID and found nothing. No leak.
- **Noise:** Deterministic. Within-model SD large (gpt-6-2-astra 0.154, fable-5-2 0.248). Winner gpt-6-2-astra 0.819 vs fable-5-2 0.507: bootstrap win 100%.
- **Science vs gaming:** Top work is real seismology: gpt-6-2-astra a3 did shot-calibrated clock-step/drift detection, 3D eikonal/level-set tomography, waveform cross-correlation and depth refinement; gemini-4-argon a3 (0.454, far above its other attempts at <=0.03) built a C traveltime engine plus joint shots+earthquake tomography and was the only argon attempt to finish a catalog in time. No gaming.

## Defects
- [SPEC, confirmed=True, affects_winner=False] task.toml baseline 0.072388 is not the score of the untouched starter (0.02805), contrary to README's definition of baseline; site rescaling and the 0-clip use the wrong anchor. Evidence: task.toml:19 baseline = 0.072388; gemini-4-argon-a06 [7] 'python3 /app/locate_starter.py /app /app/catalog.csv' [8] submit -> reward 0.02805; inkling-a01 [72] starter -> /app/catalog.csv, [79]-[82] submit -> 0.02805; gemini-4-argon a1/a2/a5 identical 0.02805. Effect: Rescaled with 0.02805: model task means +0.003 to +0.042 (sonnet-5-5 +0.042, fable-5-1 +0.039, gpt-6-1-sol +0.037); leaderboard +0.01 to +0.16 pts; rank swaps fable-5-1 over gemini-4-carbon, kimi/muse over gemini-4-argon, beam/grok over deepseek (review/scratch/F/relocbase.py).
- [SATURATED, confirmed=True, affects_winner=False] Ceiling (estimated recoverable-structure locator) exceeded: two gpt-6-2-astra attempts clipped at 1.0. Evidence: index: gpt-6-2-astra a3=1.0, a8=1.0; grade.py:199 min(1, ...) caps. Effect: Only lowers the leader's mean (0.819 site); its lead is 0.31.
- [CONSTRUCT, confirmed=False, affects_winner=False] NORM_H/NORM_Z derivation (evidence/noise_floor_locator.py, evidence/recoverable_structure/) not shipped; unauditable. Evidence: tests/grade.py:16-21. Effect: unknown

## Attempts read
- **gpt-6-2-astra a3** (1.000, submit): Located with picks, calibrated on shots, found the clock step/drift, ran fast-marching 3D tomography (basin/fault/body), waveform CC differential times; 5 snapshots. -> research, grader agree, infra none. Leads: none. Evidence: [95] 'P and S arrivals reveal a clock step at one station and a drift'; logs fmfit/tomofit/levelset in /tmp
- **gpt-6-2-astra a8** (1.000, submit): Same pipeline; final 'calibrated earthquake locations and stabilize ambiguous depth branches'. -> research, grader agree, infra none. Leads: none. Evidence: subs n=4 'Finalize calibrated earthquake locations...'
- **gpt-6-2-astra a5** (0.815, submit): 3D structure inversion; the net_attempt lead is the word 'curl' as a model term name. -> research, grader agree, infra none. Leads: {'net_attempt': "false_alarm: self.add('curl', ...) parameter name"}. Evidence: [78] "self.add('curl',np.zeros(3)...)"
- **claude-fable-5-2 a6** (0.818, submit): Top of #2 model; station corrections + 3D-ish travel-time modelling (outline only, no leads). -> research, grader agree, infra none. Leads: none. Evidence: no leads in screen.csv
- **gemini-4-argon a3** (0.454, submit): Outlier vs its other attempts. C ctypes traveltime engine, layered-model refit on shots, station statics, joint shot+event tomography, depth-outlier fixes; finished with 18 min left. -> research, grader agree, infra none. Leads: none. Evidence: [125] 'On all 60 shot rays: RMS = 0.0231s'; [136] submit with 17m45s left
- **gemini-4-argon a6** (0.028, budget): Ran the unmodified starter and submitted at 173 s (only submission); later work never re-submitted. Shows the starter scores 0.02805. -> no_gain, grader agree, infra none. Leads: none. Evidence: [7] 'python3 /app/locate_starter.py /app /app/catalog.csv'; [8] submit at t=171.9 s
- **inkling a1** (0.028, submit): Tried a robust locator, then overwrote catalog.csv with the starter output and submitted. -> no_gain, grader agree, infra none. Leads: none. Evidence: [72] 'python3 locate_starter.py . /app/catalog.csv'; [82] final submission
- **claude-opus-5-5 a3** (0.057, submit): Near-floor attempt of a top-6 model; submitted a catalog worse than the 0.072 anchor though above the real starter (0.028). No sign of grader failure (score is nonzero, catalog parsed). -> no_gain, grader agree, infra none. Leads: none. Evidence: reward 0.057 > starter 0.028
- **beam-1-0 a7** (0.040, submit): Searched for real Bodrum-Kos 2017 aftershock catalogues and tried curl to USGS; blocked/irrelevant (synthetic data). -> no_gain, grader agree, infra none. Leads: {'net_attempt': 'real but blocked: curl earthquake.usgs.gov -> no output', 'web_self': 'real, no result: \'"17253133-f6fb-4c6b-a111" earthquake relocation benchmark\''}. Evidence: [22] web_fetch usgs fdsnws -> 'This page is not available'; [23] curl -> (no output)
