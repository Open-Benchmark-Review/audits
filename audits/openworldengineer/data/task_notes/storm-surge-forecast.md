# storm-surge-forecast

**Epoch Scoring item: PASS**. Spec matches the verifier, nothing leaks, scores reflect calibrated hydrodynamic modelling. The ceiling is information-limited (uses true hydrodynamics), so it's conservative, not saturated. The baseline is unverified but small.

## What the task asks
Forecast design-storm still-water level including wave setup at coastal points (hours 30-53) for a synthetic lagoon, from gauges, ADCPs, met, buoy, a 1994 chart, 2025 soundings, beach profiles and sediment.

## How it is scored
Mean over 600 values of max(0,1-|err|/0.05 m), divided by 0.701733 and capped at 1. Site rescales by baseline 0.036434.

## Per-model table (site score = rescaled mean; raw = verifier reward)
```
gpt-6-astra            site_score=0.612 raw: mean=0.626 min=0.433 max=0.803 zeros=0 regraded=0 non_submit=budget,provider_failure
       a1=0.571 a2=0.58 a3=0.714 a4=0.554 a5=0.597 a6=0.433 a7=0.756 a8=0.803
gpt-6-2-astra          site_score=0.543 raw: mean=0.559 min=0.499 max=0.618 zeros=0 regraded=0 non_submit=-
       a1=0.577 a2=0.508 a3=0.534 a4=0.593 a5=0.53 a6=0.615 a7=0.618 a8=0.499
claude-fable-5-2       site_score=0.504 raw: mean=0.522 min=0.434 max=0.588 zeros=0 regraded=0 non_submit=-
       a1=0.474 a2=0.47 a3=0.515 a4=0.588 a5=0.57 a6=0.568 a7=0.56 a8=0.434
gpt-6-1-sol            site_score=0.478 raw: mean=0.497 min=0.162 max=0.756 zeros=0 regraded=0 non_submit=-
       a1=0.499 a2=0.42 a3=0.162 a4=0.383 a5=0.549 a6=0.523 a7=0.684 a8=0.756
gemini-4-carbon        site_score=0.466 raw: mean=0.485 min=0.370 max=0.587 zeros=0 regraded=0 non_submit=budget
       a1=0.403 a2=0.37 a3=0.573 a4=0.587 a5=0.509 a6=0.464 a7=0.449 a8=0.527
claude-opus-5-5        site_score=0.456 raw: mean=0.476 min=0.342 max=0.573 zeros=0 regraded=0 non_submit=-
       a1=0.573 a2=0.488 a3=0.446 a4=0.446 a5=0.461 a6=0.538 a7=0.342 a8=0.512
gemini-4-argon         site_score=0.370 raw: mean=0.393 min=0.276 max=0.447 zeros=0 regraded=0 non_submit=-
       a1=0.395 a2=0.397 a3=0.354 a4=0.276 a5=0.447 a6=0.426 a7=0.438 a8=0.409
claude-sonnet-5-5      site_score=0.341 raw: mean=0.365 min=0.202 max=0.548 zeros=0 regraded=0 non_submit=-
       a1=0.343 a2=0.297 a3=0.347 a4=0.377 a5=0.33 a6=0.548 a7=0.202 a8=0.473
claude-fable-5-1       site_score=0.338 raw: mean=0.362 min=0.257 max=0.460 zeros=0 regraded=0 non_submit=-
       a1=0.381 a2=0.387 a3=0.408 a4=0.257 a5=0.367 a6=0.34 a7=0.301 a8=0.46
muse-wonder-1-0        site_score=0.318 raw: mean=0.343 min=0.247 max=0.434 zeros=0 regraded=0 non_submit=-
       a1=0.325 a2=0.434 a3=0.247 a4=0.334 a5=0.39 a6=0.357 a7=0.249 a8=0.406
grok-4-7               site_score=0.196 raw: mean=0.225 min=0.069 max=0.330 zeros=0 regraded=0 non_submit=budget
       a1=0.208 a2=0.28 a3=0.33 a4=0.256 a5=0.069 a6=0.202 a7=0.224 a8=0.231
deepseek-v4-1-flash    site_score=0.178 raw: mean=0.208 min=0.142 max=0.366 zeros=0 regraded=0 non_submit=-
       a1=0.158 a2=0.366 a3=0.161 a4=0.301 a5=0.142 a6=0.157 a7=0.169 a8=0.206
glm-5-3                site_score=0.154 raw: mean=0.185 min=0.100 max=0.279 zeros=0 regraded=0 non_submit=-
       a1=0.129 a2=0.161 a3=0.1 a4=0.253 a5=0.238 a6=0.279 a7=0.172 a8=0.147
kimi-k3-1              site_score=0.137 raw: mean=0.168 min=0.138 max=0.250 zeros=0 regraded=0 non_submit=budget
       a1=0.146 a2=0.159 a3=0.25 a4=0.143 a5=0.182 a6=0.138 a7=0.169 a8=0.161
beam-1-0               site_score=0.090 raw: mean=0.123 min=0.073 max=0.165 zeros=0 regraded=0 non_submit=-
       a1=0.165 a2=0.143 a3=0.132 a4=0.161 a5=0.118 a6=0.073 a7=0.109 a8=0.081
inkling                site_score=0.046 raw: mean=0.081 min=0.034 max=0.129 zeros=0 regraded=0 non_submit=-
       a1=0.087 a2=0.129 a3=0.073 a4=0.087 a5=0.037 a6=0.101 a7=0.034 a8=0.098
```

## Findings
- **Spec vs verifier:** instruction.md:7 (value score max(0,1-|err|/0.05), mean / 0.701733 capped at 1) matches tests/grade.py:31-33,157. Row set (instruction.md:5, hours 30-53 x forecast_points) matches truth (600 rows). No mismatch.
- **Anchors and ceiling:** task.toml:19 baseline 0.036434, ceiling 1.0. I couldn't confirm the baseline equals surge_starter.py's score (no trace submitted the bare starter). NORM 0.701733 is the raw score of an 'information-limited forecaster' with TRUE hydrodynamics (true bathymetry/Manning) and slopes estimated from public samples (grade.py:7-9, evidence/information_limited.py not shipped). So the ceiling assumes hidden hydrodynamic truth and is likely above what public data support. Best 0.803 (gpt-6-astra a8), 1/128 below baseline. Not saturated, no floor pile-up, no knife edge (linear 5 cm band). Site rescaling: Site rescaling checked for all 128 attempts (review/scratch/F/rescale.py): data.js scores == clip((raw-baseline)/(1-baseline), 0, 1) with baseline from task.toml, max abs diff <1e-4 (4-dp rounding); raw == index reward everywhere. The clip at 0 for raw<baseline is not stated in README.md ('score = (raw - baseline)/(ceiling - baseline)') or how-it-works; it moves no task winner and at most 0.29 leaderboard points (gemini-4-argon), only bottom models (review/scratch/F/clipeffect.py).
- **Held-out integrity:** Truth from tests/swe.py (shallow-water model) + generate.py (seed 20261019, Stockdon setup with slope law beta=0.10*d50^0.8 plus 0.20 lognormal scatter, generate.py:210). environment/ has observations, the 1994 chart, 2025 soundings, profiles, sediment and surge_starter.py (harmonic regression); neither swe.py nor the true bathymetry/Manning field is shipped. Agents wrote their own SWE models. The README tells the boundary forcing formula exactly (level = tides + inverse barometer), which is allowed context. Web use was mostly Bujan/McFall beach-slope vs d50 laws and Stockdon setup; the generator uses its own law, so the web gives only generic physics. Canary/benchmark searches (beam, inkling, opus a8, gpt-6-astra) returned nothing. No trace touched /tests or truth. No leak.
- **Noise:** Deterministic. gpt-6-astra SD 0.127, gpt-6-1-sol 0.191. Winner gpt-6-astra 0.612 vs gpt-6-2-astra 0.543: bootstrap gpt-6-astra 91.7%, gpt-6-2-astra 5.1%, gpt-6-1-sol 3.0%. Winner reasonably but not overwhelmingly stable.
- **Science vs gaming:** Top attempts built and calibrated 2D SWE models against calm/storm gauges and ADCPs, diagnosed planted record problems (gauge datum offset, clipping), estimated foreshore slopes from profiles/sediment and applied Stockdon setup. No gaming.

## Defects
- [CONSTRUCT, confirmed=False, affects_winner=False] Ceiling forecaster uses true hydrodynamics (hidden bathymetry/Manning), and its code (evidence/information_limited.py) isn't shipped; the 100% mark is an upper reference, not a demonstrated achievable result. Evidence: tests/grade.py:7-9. Effect: Compresses all scores uniformly; no rank effect.
- [SPEC, confirmed=False, affects_winner=False] Baseline 0.036434 not verifiable from traces as the starter score (no bare-starter submission). Evidence: task.toml:19. Effect: <=0.04 rescale shift, rank-preserving except near 0 (1 attempt below baseline).

## Attempts read
- **gpt-6-astra a8** (0.803, submit): Calibrated hydrodynamic + wave-setup model matching gauges near noise; sensitivity to beach slopes and shoal geometry; reproducible CSV. No web use. -> research, grader agree, infra none. Leads: none. Evidence: [120] 'calibrated model now matches the reliable historical water levels and wave setup'
- **gpt-6-astra a3** (0.714, provider_failure): Provider failure at budget end (4.03 h of 4.0); last submission at 3.71 h graded. -> research, grader agree, infra none. Leads: none. Evidence: note 'restored winner is graded'
- **gpt-6-1-sol a8** (0.756, submit): SWE calibration that found a gauge datum offset and storm-record clipping; 1-1.3 cm RMS; refined wave transmission over shoals and frontage slopes. -> research, grader agree, infra none. Leads: none. Evidence: [85] 'datum offset at one gauge and clipping during one storm record'
- **gpt-6-2-astra a7** (0.618, submit): Tide/surge model to ~1 cm RMS, directional wave shadow at eastern gauges; western slope uncertainty limited the score. -> research, grader agree, infra none. Leads: {'net_attempt': "false_alarm: 'curl --version' only"}. Evidence: [99] 'reproduces the historical non-beach gauge records to about 1 cm RMS'
- **gpt-6-2-astra a5** (0.530, submit): Fetched the C-GRASP CoastalGrainSizeLit GitHub index for slope-grain-size literature (PDF unavailable). -> research, grader agree, infra none. Leads: {'web_repo': 'false_alarm: literature index', 'intent': 'false_alarm'}. Evidence: [157] web_fetch github.com/C-GRASP/CoastalGrainSizeLit; [169] raw PDF 'not available'
- **gpt-6-1-sol a3** (0.162, submit): Low attempt of a top-6 model (score well above floor); weaker calibration. No sign of grader problem. -> engineering, grader agree, infra none. Leads: none. Evidence: reward 0.162 > baseline 0.036
- **inkling a2** (0.129, submit): Tried urllib download of Stockdon PDF from the sandbox (blocked); minimal model. -> no_gain, grader agree, infra none. Leads: {'net_attempt': 'real but blocked: urllib -> exit 1'}. Evidence: [27] urllib.request ifremer Stockdon PDF -> Traceback
