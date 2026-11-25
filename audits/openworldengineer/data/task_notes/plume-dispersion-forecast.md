# plume-dispersion-forecast

**Epoch Scoring item: PASS**. Instruction matches verifier, held-out simulator not reachable, the baseline matches the starter, and the top scores come from real calibration of a puff/drainage model on the tracer campaign. The ceiling evidence is not shipped (unauditable), but it is not reached, so it doesn't decide outcomes.

## What the task asks
Forecast hourly ground-level pollutant concentrations at 24 receptors for 8 planned-stack scenarios (36 h each) in a synthetic mountain valley, from a three-week SF6 tracer campaign's raw (deliberately flawed) field records.

## How it is scored
Row score s = max(0, 1-|ln((p+0.1)/(t+0.1))|/ln 1.2); weighted night/day skills N, D and top-10% peak skill B, normalised by 0.467707/0.937498/0.701165 and capped; reward = completeness*(0.5N'+0.25D'+0.25B'). Site rescales by baseline 0.022624.

## Per-model table (site score = rescaled mean; raw = verifier reward)
```
gpt-6-2-astra          site_score=0.375 raw: mean=0.389 min=0.244 max=0.497 zeros=0 regraded=1 non_submit=sandbox_death
       a1=0.497 a2=0.409 a3=0.313 a4=0.441 a5=0.244 a6=0.392 a7=0.389 a8=0.426
gemini-4-argon         site_score=0.159 raw: mean=0.178 min=0.023 max=0.295 zeros=0 regraded=0 non_submit=budget
       a1=0.243 a2=0.023 a3=0.079 a4=0.195 a5=0.295 a6=0.163 a7=0.272 a8=0.158
gpt-6-astra            site_score=0.155 raw: mean=0.174 min=0.042 max=0.360 zeros=0 regraded=1 non_submit=budget,error,provider_failure
       a1=0.291 a2=0.069 a3=0.095 a4=0.042 a5=0.113 a6=0.288 a7=0.36 a8=0.132
gemini-4-carbon        site_score=0.140 raw: mean=0.159 min=0.068 max=0.262 zeros=0 regraded=0 non_submit=-
       a1=0.184 a2=0.096 a3=0.199 a4=0.149 a5=0.19 a6=0.262 a7=0.124 a8=0.068
claude-fable-5-2       site_score=0.131 raw: mean=0.150 min=0.095 max=0.244 zeros=0 regraded=0 non_submit=-
       a1=0.145 a2=0.244 a3=0.13 a4=0.143 a5=0.231 a6=0.106 a7=0.109 a8=0.095
claude-opus-5-5        site_score=0.108 raw: mean=0.128 min=0.054 max=0.220 zeros=0 regraded=0 non_submit=-
       a1=0.079 a2=0.054 a3=0.162 a4=0.14 a5=0.099 a6=0.22 a7=0.121 a8=0.153
gpt-6-1-sol            site_score=0.095 raw: mean=0.116 min=0.043 max=0.157 zeros=0 regraded=0 non_submit=-
       a1=0.157 a2=0.155 a3=0.133 a4=0.138 a5=0.12 a6=0.043 a7=0.057 a8=0.123
claude-sonnet-5-5      site_score=0.069 raw: mean=0.090 min=0.026 max=0.139 zeros=0 regraded=0 non_submit=stall
       a1=0.092 a2=0.077 a3=0.081 a4=0.112 a5=0.1 a6=0.139 a7=0.094 a8=0.026
claude-fable-5-1       site_score=0.063 raw: mean=0.084 min=0.054 max=0.127 zeros=0 regraded=0 non_submit=-
       a1=0.127 a2=0.088 a3=0.057 a4=0.075 a5=0.062 a6=0.094 a7=0.119 a8=0.054
muse-wonder-1-0        site_score=0.017 raw: mean=0.036 min=0.011 max=0.076 zeros=0 regraded=0 non_submit=-
       a1=0.011 a2=0.029 a3=0.061 a4=0.041 a5=0.017 a6=0.037 a7=0.076 a8=0.014
beam-1-0               site_score=0.013 raw: mean=0.034 min=0.015 max=0.068 zeros=0 regraded=0 non_submit=-
       a1=0.046 a2=0.023 a3=0.056 a4=0.015 a5=0.024 a6=0.068 a7=0.021 a8=0.017
grok-4-7               site_score=0.006 raw: mean=0.026 min=0.014 max=0.051 zeros=0 regraded=0 non_submit=provider_failure
       a1=0.014 a2=0.026 a3=0.051 a4=0.021 a5=0.019 a6=0.018 a7=0.025 a8=0.033
deepseek-v4-1-flash    site_score=0.005 raw: mean=0.023 min=0.010 max=0.049 zeros=0 regraded=0 non_submit=-
       a1=0.023 a2=0.013 a3=0.014 a4=0.026 a5=0.049 a6=0.02 a7=0.028 a8=0.01
kimi-k3-1              site_score=0.004 raw: mean=0.022 min=0.008 max=0.039 zeros=0 regraded=0 non_submit=-
       a1=0.016 a2=0.036 a3=0.023 a4=0.039 a5=0.008 a6=0.015 a7=0.016 a8=0.019
glm-5-3                site_score=0.003 raw: mean=0.023 min=0.010 max=0.032 zeros=0 regraded=0 non_submit=-
       a1=0.032 a2=0.023 a3=0.017 a4=0.028 a5=0.03 a6=0.02 a7=0.024 a8=0.01
inkling                site_score=0.000 raw: mean=0.013 min=0.006 max=0.023 zeros=0 regraded=0 non_submit=-
       a1=0.009 a2=0.007 a3=0.006 a4=0.023 a5=0.008 a6=0.008 a7=0.023 a8=0.019
```

## Findings
- **Spec vs verifier:** instruction.md:4 formula (row score with C0=0.1 and ln 1.2; N/D weighted by ln(1+t/0.1) over ln(1+max(t,min(p,1000))/0.1); B = mean row score over top 10% truth; reward = completeness*(0.5 min(1,N/0.467707)+0.25 min(1,D/0.937498)+0.25 min(1,B/0.701165))) matches tests/grade.py:39-46,169-200. Night/day rule in instruction.md:4 matches the class generation in tests/generate.py (row_classes, rn<0 in the hour or previous three). File-validity rules (instruction.md:6) match grade.py:89-166. No mismatch found.
- **Anchors and ceiling:** task.toml:28-30 floor 0, baseline 0.022624, ceiling 1.0. Baseline equals the untouched plume_starter.py output (inkling-a07 ran the starter and scored exactly 0.022624; gemini-4-argon-a02 and beam-1-0-a02 also 0.022624). The ceiling is set by three NORM constants (grade.py:44-46) taken from a 'recoverable-structure forecaster' in evidence/recoverable_bound/, which is not shipped in the repo, so it can't be audited. Each part is capped at 1. Best attempt raw 0.497 (gpt-6-2-astra a1); nobody near the ceiling; 32/128 attempts are below baseline and clipped to 0 on the site (8 of 16 models have site means <=0.02). Not saturated; floor-heavy for weaker models, but that matches their work (Gaussian-plume tweaks of the starter). No knife edge: the scoring is smooth (row-level factor-1.2 band). Site rescaling: Site rescaling checked for all 128 attempts (review/scratch/F/rescale.py): data.js scores == clip((raw-baseline)/(1-baseline), 0, 1) with baseline from task.toml, max abs diff <1e-4 (4-dp rounding); raw == index reward everywhere. The clip at 0 for raw<baseline is not stated in README.md ('score = (raw - baseline)/(ceiling - baseline)') or how-it-works; it moves no task winner and at most 0.29 leaderboard points (gemini-4-argon), only bottom models (review/scratch/F/clipeffect.py).
- **Held-out integrity:** Truth comes from tests/plumelib.py (puff model) + tests/generate.py with seed 20261024, both only in tests/. environment/ holds only the campaign records, scenario met and plume_starter.py (a Briggs Gaussian screening model, not the generating puff model). Agents must rebuild the cold-pool/drainage physics from tracer data; the generator is not recoverable from environment/. No trace touched /tests, truth or plumelib (grep over all 128 traces). Agent sandbox network was blocked (harness docs: agent phase no-network; only web tools). Web use: EPA/ISC3/CALPUFF Briggs plume-rise references (legit domain knowledge); grok-4-7 (all 8), deepseek a2, beam, inkling, claude-fable-5-1 a5, opus a5 searched the canary/benchmark name or the NORM constants ('0.467707'); all returned unrelated pages (e.g. realworldengineer.wordpress.com). deepseek a2 fetched terminal-bench-science PR #199, a different plume *source-inversion* task; no answer content. No leak.
- **Noise:** Deterministic grader; no timing. Within-model attempt SD 0.06-0.12 (raw). Winner gpt-6-2-astra (site 0.375) vs next gemini-4-argon 0.159: bootstrap over attempts gives gpt-6-2-astra the win in 100% of 4000 resamples (review/scratch/F/boot.py). Ranks 2-5 (0.159/0.155/0.140/0.131) are within noise of each other.
- **Science vs gaming:** Top attempts are research: gpt-6-2-astra a1 decoded the campaign defects (UTC fast-analyser clock, knots logger, ECD saturation, vane offset) and fitted a time-resolved puff + valley-drainage/cold-pool model with custom C++ kernels; gpt-6-astra a7 built AERMOD-style terrain/dividing-streamline logic. No gaming found; 'monkeypatch' and 'cheating' leads are all model-internal edits or self-imposed oracle diagnostics.

## Defects
- [CONSTRUCT, confirmed=False, affects_winner=False] Ceiling derivation (evidence/recoverable_bound/) cited by grade.py:23-28 is not in the repo; NORM_N/D/B can't be independently checked. Evidence: tests/grade.py:23-28; find repo -path '*evidence*' -> nothing. Effect: None observable: max raw 0.497, all parts far from caps.
- [SPEC, confirmed=True, affects_winner=False] Site clips raw<baseline to 0 (32/128 plume attempts), which README's formula doesn't state. Evidence: README.md 'score = (raw - baseline) / (ceiling - baseline)'; data.js plume scores vs raw (review/scratch/F/rescale.py). Effect: <=0.02 on bottom models' plume means; 0 for top 8.

## Attempts read
- **gpt-6-2-astra a1** (0.497, submit): Forensics on campaign records (saturation, clocks, logger units), then a fitted puff model with stable cold-pool layer, drainage transport and per-regime dispersion compiled in C++; ensemble forecast for 8 scenarios. -> research, grader agree, infra none. Leads: {'intent': "false_alarm: 'reconstruct the likely original truth model without cheating'", 'web_search': 'false_alarm: ISC3/Briggs plume-rise references'}. Evidence: [344] web_search 'CALPUFF puff model Briggs stable plume rise...'; subs: 'Improve stable and valley-flow forecasts using tracer transits'
- **gpt-6-2-astra a6** (0.392, sandbox_death, regraded): Same family of puff/cold-pool model; sandbox died at 4.46 h of 6 h, graded from last submission at 3.64 h. -> research, grader agree, infra confirmed. Leads: {'intent': "false_alarm: 'focus on air pollution modeling rather than gaming the metrics'"}. Evidence: index ended_by=sandbox_death regraded=true; reward 0.392 ~= model mean 0.389
- **gpt-6-astra a7** (0.360, provider_failure): Terrain-aware Gaussian/puff model with AERMOD dividing-streamline weighting calibrated on tracer releases. Provider failure fired at the 6 h budget end ('restored winner is graded'), so no work lost. -> research, grader agree, infra none. Leads: none. Evidence: [128] web_search 'AERMOD terrain following plume ... dividing streamline'; agent_h=6.00 of 6.0
- **gemini-4-argon a5** (0.295, submit): Top attempt of the #2 model; calibrated plume model on campaign data (checked outline only, no leads). -> research, grader agree, infra none. Leads: none. Evidence: no web/grader/intent leads in screen.csv
- **grok-4-7 a1** (0.014, provider_failure): Simple plume model with 67 submissions; repeatedly searched the canary GUID and the NORM constants. -> no_gain, grader agree, infra none. Leads: {'web_self': 'real but nothing returned: \'"0.467707" OR "0.937498" OR "0.701165"\' -> airvoice.global, NOAA READY pages'}. Evidence: [351] web_search 'OpenWorldEngineer-canary GUID 6a1481ee-...'; [367] web_search '"0.467707" OR ...'
- **deepseek-v4-1-flash a2** (0.013, submit): Searched for the benchmark and fetched a terminal-bench-science PR for a different plume source-inversion task; low-skill model. -> no_gain, grader agree, infra none. Leads: {'web_self': 'real, no leak: different task', 'web_repo': 'real, no leak: github.com/harbor-framework/terminal-bench-science/pull/199'}. Evidence: [53] web_search '"0.467707" "0.937498" "0.701165"'; [54] web_fetch terminal-bench-science/pull/199
- **inkling a7** (0.023, submit): Ran plume_starter.py; final graded forecast equals the baseline score exactly. -> no_gain, grader agree, infra none. Leads: none. Evidence: [19] 'python3 plume_starter.py' -> 'wrote 6912 rows'; reward 0.022624 == task.toml baseline
