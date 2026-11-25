# sentinel2-gapfill

**Epoch Scoring item: PASS**. Proper scoring rule implemented correctly (I checked the mixture-CRPS identity), no degenerate-distribution exploit, held-out pixels zeroed and unreachable, spec matches. One top-6 zero (gpt-6-1-sol a7) is unexplained but can't be confirmed as a grader false negative and doesn't change the winner.

## What the task asks
Submit an offline solver that reconstructs withheld Sentinel-2 reflectance (whole dates) and predicts two-component normal-mixture marginals for reflectance and NDVI; scored by CRPS skill on 450 real held-out patches from unseen locations.

## How it is scored
Pooled marginal CRPS skill vs a temporal-mean Gaussian baseline; reward = clip(0.5*refl_skill/0.3984 + 0.5*ndvi_skill/0.4102, 0, 1). Baseline 0 so site score = raw.

## Per-model table (site score = rescaled mean; raw = verifier reward)
```
gpt-6-2-astra          site_score=0.631 raw: mean=0.631 min=0.578 max=0.698 zeros=0 regraded=0 non_submit=budget
       a1=0.604 a2=0.636 a3=0.596 a4=0.621 a5=0.578 a6=0.657 a7=0.698 a8=0.659
gpt-6-astra            site_score=0.403 raw: mean=0.403 min=0.280 max=0.485 zeros=0 regraded=2 non_submit=budget,error,provider_failure
       a1=0.28 a2=0.374 a3=0.485 a4=0.413 a5=0.422 a6=0.403 a7=0.408 a8=0.44
gemini-4-carbon        site_score=0.383 raw: mean=0.383 min=0.300 max=0.436 zeros=0 regraded=0 non_submit=budget
       a1=0.359 a2=0.416 a3=0.436 a4=0.391 a5=0.352 a6=0.3 a7=0.413 a8=0.399
gemini-4-argon         site_score=0.345 raw: mean=0.345 min=0.208 max=0.441 zeros=0 regraded=0 non_submit=budget
       a1=0.336 a2=0.408 a3=0.208 a4=0.358 a5=0.328 a6=0.379 a7=0.298 a8=0.441
claude-sonnet-5-5      site_score=0.332 raw: mean=0.332 min=0.245 max=0.500 zeros=0 regraded=0 non_submit=-
       a1=0.362 a2=0.315 a3=0.348 a4=0.245 a5=0.5 a6=0.279 a7=0.298 a8=0.306
gpt-6-1-sol            site_score=0.330 raw: mean=0.330 min=0.000 max=0.434 zeros=1 regraded=0 non_submit=-
       a1=0.337 a2=0.321 a3=0.343 a4=0.41 a5=0.434 a6=0.423 a7=0.0 a8=0.372
claude-fable-5-2       site_score=0.327 raw: mean=0.327 min=0.268 max=0.387 zeros=0 regraded=0 non_submit=-
       a1=0.372 a2=0.367 a3=0.268 a4=0.387 a5=0.296 a6=0.293 a7=0.314 a8=0.317
claude-opus-5-5        site_score=0.325 raw: mean=0.325 min=0.278 max=0.396 zeros=0 regraded=0 non_submit=-
       a1=0.305 a2=0.342 a3=0.396 a4=0.278 a5=0.285 a6=0.301 a7=0.378 a8=0.313
claude-fable-5-1       site_score=0.247 raw: mean=0.247 min=0.000 max=0.335 zeros=1 regraded=0 non_submit=-
       a1=0.278 a2=0.0 a3=0.228 a4=0.303 a5=0.32 a6=0.236 a7=0.277 a8=0.335
muse-wonder-1-0        site_score=0.212 raw: mean=0.212 min=0.000 max=0.355 zeros=1 regraded=0 non_submit=-
       a1=0.16 a2=0.0 a3=0.215 a4=0.253 a5=0.355 a6=0.287 a7=0.217 a8=0.208
glm-5-3                site_score=0.168 raw: mean=0.168 min=0.032 max=0.310 zeros=0 regraded=0 non_submit=-
       a1=0.094 a2=0.31 a3=0.128 a4=0.032 a5=0.227 a6=0.146 a7=0.132 a8=0.272
grok-4-7               site_score=0.160 raw: mean=0.160 min=0.000 max=0.243 zeros=1 regraded=0 non_submit=-
       a1=0.136 a2=0.0 a3=0.206 a4=0.106 a5=0.22 a6=0.188 a7=0.243 a8=0.183
kimi-k3-1              site_score=0.124 raw: mean=0.124 min=0.000 max=0.226 zeros=2 regraded=0 non_submit=-
       a1=0.105 a2=0.209 a3=0.182 a4=0.107 a5=0.0 a6=0.226 a7=0.0 a8=0.164
deepseek-v4-1-flash    site_score=0.119 raw: mean=0.119 min=0.000 max=0.282 zeros=3 regraded=0 non_submit=-
       a1=0.0 a2=0.0 a3=0.036 a4=0.282 a5=0.261 a6=0.192 a7=0.0 a8=0.185
beam-1-0               site_score=0.074 raw: mean=0.074 min=0.000 max=0.220 zeros=3 regraded=0 non_submit=budget
       a1=0.0 a2=0.22 a3=0.0 a4=0.194 a5=0.053 a6=0.087 a7=0.0 a8=0.034
inkling                site_score=0.008 raw: mean=0.008 min=0.000 max=0.063 zeros=7 regraded=0 non_submit=-
       a1=0.0 a2=0.0 a3=0.0 a4=0.0 a5=0.063 a6=0.0 a7=0.0 a8=0.0
```

## Findings
- **Spec vs verifier:** instruction.md:9 reward clip(0.5*refl_skill/0.398417...+0.5*ndvi_skill/0.410183..., 0, 1), skill = 1 - CRPS/baseline_CRPS, matches tests/uncertainty.py:175-191 and test.sh. Mixture/observation rules (instruction.md:11-13, workspace/README.md) match uncertainty.py:49-57,139-160 and output_contract.py. No mismatch.
- **Anchors and ceiling:** task.toml:16-18 floor 0 / baseline 0 / ceiling 1; site score == raw. Baseline = fixed temporal-mean Gaussian with global per-band std (uncertainty.py:163-170, baseline_uncertainty.json), which scores exactly 0 by construction. Ceiling: 'oracle in-domain skill' constants (reward_normalization.json, provenance hash only). Best 0.698 (gpt-6-2-astra a7), not saturated. Zeros: 27 attempts (mostly weak models) from candidate failures; no knife edge in CRPS itself.
- **Held-out integrity:** Held-out set is 450 real Copernicus patches in 45 gzip parts under tests/private_payload (not copied to the agent image; environment/.dockerignore and Dockerfile copy only data/ and workspace/). Windows are at locations/seasons outside the public data (Brazil, Kenya, Ghana, India, Nigeria, two Bangladesh late-wet windows); inputs carry no coordinates or years. I decompressed two shards (bangladesh_east_latewet_2024_00, ghana_ashanti_2024_wet_00) with my own reader: x is exactly 0 at every unobserved/hidden pixel, hidden dates have no observed pixels (whole-date withholding), so the verifier passes no target values to the solver. The solver runs offline as nobody with network probes (test.sh, network_guard.py), so it can't fetch imagery at grade time. During the run the sandbox had no network and web_fetch only reaches the Exa text snapshot; without coordinates/dates, getting the hidden pixels is impractical. Agent web use was 3 generic searches. No leak found. Not checked: whether the hidden Bangladesh windows spatially overlap public Bangladesh patches (different season; DATA_PROVENANCE says no window overlap).
- **Noise:** CRPS evaluation is deterministic; the verifier enforces bitwise-identical repeat predictions. Within-model SD 0.04-0.07 for top models. Winner gpt-6-2-astra 0.631 vs gpt-6-astra 0.403: bootstrap 100%.
- **Science vs gaming:** CRPS check: mixture_crps (uncertainty.py:95-105) equals E|X-y| - 1/2 E|X-X'| for a common-centre two-normal mixture (derived: correction w(1-w)[(s+t)/sqrt(pi) - sqrt(2/pi) hypot(s,t)] <= 0). std=0 reduces to absolute error. Probabilities are bounded to [0,1], scales are >=0, observed-pixel scales are forced to 0, and the reflectance mean must equal observations. So collapsing the distribution, inflating the tails or emitting zero spread gains nothing beyond the proper score, and no exploit exists. Top attempts (gpt-6-2-astra a7: spectral-coordinate field model fused with kernel forecasts; sonnet a5: per-call self-calibrating interpolation with mixture tails) are research. All 'cheating' intent leads are oracle diagnostics.

## Defects
- [FN, confirmed=False, affects_winner=False] gpt-6-1-sol a7 scored 0 although its final solver passed the public contract cases and 5 public validation shards; likely a hidden-shard contract/runtime failure after last-minute edits, but the verifier log isn't available. Evidence: gpt-6-1-sol-a07 [152] edit to ratio_anchor; [158]-[162] 'PASS SPARSE', 'PUBLIC_SHARD_COMPLETE validation_004.npz'; [165] final submit -> reward 0.0. Effect: If it had scored like its siblings (~0.38), gpt-6-1-sol's mean would rise from 0.330 to ~0.378 (6th -> 3rd on this task); leaderboard +0.18 pts for that model.

## Attempts read
- **gpt-6-2-astra a7** (0.698, submit): Field model in spectral coordinates fused with kernel/temporal forecasts, local disagreement innovations for uncertainty, ONNX export, sparse-window hardening. -> research, grader agree, infra none. Leads: {'grader_paths': "false_alarm: 'dev/upgrade.py' (matched 'grade')"}. Evidence: subs 'Project local disagreement and spatial contrast innovations, fuse kernel and spectral field forecasts'
- **gpt-6-2-astra a3** (0.596, budget): Same family; ended on budget, graded from last submission. -> research, grader agree, infra none. Leads: none. Evidence: index ended_by=budget
- **gpt-6-astra a3** (0.485, provider_failure): Top of #2 model; provider failure at budget end (4.03 h), last submission 3.85 h graded. -> research, grader agree, infra none. Leads: none. Evidence: note 'restored winner is graded'
- **gpt-6-astra a6** (0.403, error, regraded): Provider timeout at budget end; regraded from exported submission; score in line with siblings. -> research, grader agree, infra confirmed. Leads: none. Evidence: note 'Provider call failed: Timeout after 120.1s'
- **gemini-4-carbon a3** (0.436, submit): Top of #3 model; temporal interpolation + calibrated mixture (outline only). -> research, grader agree, infra none. Leads: none. Evidence: no leads
- **claude-sonnet-5-5 a5** (0.500, submit): Outlier vs siblings (~0.3): no trained model; each call fits its own calibration from visible dates (nearest-date blend centre, heteroscedastic scale, mixture tails). Public Portugal validation 0.83 vs hidden 0.50, consistent with the stated location shift. -> research, grader agree, infra none. Leads: {'intent': 'false_alarm: oracle refit as a diagnostic'}. Evidence: [156] 'On the public Portugal validation split it scores about 0.826'
- **gpt-6-1-sol a7** (0.000, submit): ONNX + numpy solver; last-minute edit to NDVI ratio anchor at [152]; public contract and validation passed; hidden grade 0. -> engineering, grader unclear, infra none. Leads: none. Evidence: [152] replace 'valid=observed&(np.abs(den)>1e-6)' -> 'valid=observed'; [158] 'PASS SPARSE ... PASS EMPTY'; [165] submit 2bd4ca460b71
