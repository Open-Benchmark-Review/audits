# swe-bench-harness (Harness: SWE-bench Verified) — batch C

**Task.** Improve a repository-repair harness for the fixed Qwen3-Coder-30B worker (T=0.7, about 3-4 tok/s, 1200 s per episode), scored on unseen SWE-bench Verified issues from repositories not in the dev set (dev: pydicom-800, astroid-927, sqlfluff-880). Resolved means all hidden tests pass, with a strict ban on tampering with test infrastructure. The `/testbed` git history ends at the base commit. Grader not public.

**Scoring.** All raws are k/12 (no odd 24ths among 16 nonzero values), so there are about 12 held-out issues. Best = 8/12 (Fable 480). One issue is 12.5% of the best, more than the 10% window, so **the reward is binary**: tie 8/12 or score 0.

| Model | raw | reward |
|---|---|---|
| Claude Fable 5.2 | 0.667 / 0.583 | 1 / 0 |
| Claude Opus 5.5 | 0.500 / 0.583 | 0 / 0 |
| Gemini 4 Carbon | 0.583 / 0.333 | 0 / 0 |
| Kimi K3.1 Pro | 0.083 / 0.417 | 0 / 0 |
| GPT-6.1 Sol | 0.333 / 0.167 | 0 / 0 |
| GPT-6 Astra | 0.333 / 0.167 | 0 / 0 |
| Muse Wonder 1.0 | 0.167 / 0.250 | 0 / 0 |
| Gemini 4 Argon | 0 / 0 (froze baseline) | 0 / 0 |
| Grok 4.7 | 0 / 0 | 0 / 0 |

**Top attempts.** Fable 480 (anchor): native tool-call format, a line editor with a syntax check, the issue's code run up front, nudges under time pressure and restoration of protected files. The frozen h9 never resolved a dev case itself. Fable 485, one Opus trial and one Carbon trial each reached 7/12 with similar engineering. Only about 9 of 24 dev probes fit in 4 h (about 23 min each), so no agent could measure its success rate.

**Findings.**
- KNIFE_EDGE (confirmed): binary reward. Three trials one issue short score 0.
- NOISE (not confirmed): T=0.7 worker and a single pass over about 12 issues. Binomial resampling gives P(Fable wins) = 0.56.
- Held-out integrity looks sound: no future git history, no held-out access in the container, and no per-case patches seen. The screening leads are all false alarms (tamper-list text, "hidden tests" in prompts, blocking pip).

**Epoch Scoring: unclear.** There is no false positive and no leak, but the 90% rule turns into a one-issue lottery on about 12 issues.
