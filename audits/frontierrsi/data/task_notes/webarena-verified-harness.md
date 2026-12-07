# webarena-verified-harness (Harness: WebArena-Verified) — batch C

**Task (site summary only).** Improve a web-agent harness for the fixed Qwen3-Coder-30B worker on self-hosted shopping, admin and forum sites. Scored on unseen tasks from templates that no dev case uses. Browser actions and answers must come from the worker. Grader not public.

**What can be checked.** Trajectories are 404 for all 19 trials, so only data.js and the run list are available. The two agree. Raws are k/24 (about 24 tasks). Best = 12/24 (Opus 188). 11/24 gives 0.167 (Argon 196, verified) and 10/24 or lower gives 0.

| Model | raw | reward |
|---|---|---|
| Claude Opus 5.5 | 0.500 / 0.375 | 1 / 0 |
| Gemini 4 Argon | 0.458 / 0.417 | 0.167 / 0 |
| Gemini 4 Carbon | 0.375 / 0.417 | 0 / 0 |
| Kimi K3.1 Pro | 0.417 / 0.375 | 0 / 0 |
| Claude Fable 5.2 | 0.375 / 0.292 | 0 / 0 |
| GPT-6 Astra | 0.333 / 0.292 | 0 / 0 |
| GPT-6.1 Sol | 0.292 / 0.208 | 0 / 0 |
| Muse Wonder 1.0 | 0.208 / 0.167 | 0 / 0 |
| Grok 4.7 | 0.167 / 0.042 | 0 / 0 |

**What cannot be checked.** I could not check:
- whether the anchor is valid
- whether any harness supplied actions or answers itself (the rule exists, but its enforcement is unknown)
- held-out access
- infrastructure failures
- the spec against the grader

WebArena-Verified answers are public, so the provenance rule matters and cannot be audited here.

**Findings.** KNIFE_EDGE confirmed (one task = 0.833 reward; 16 of 18 trials score 0). NOISE not confirmed: binomial resampling gives P(Opus wins) = 0.36, with Argon at 0.29 and Carbon and Kimi at 0.14 each. INFRA confirmed: no trajectories.

**Epoch Scoring: unclear.**
