# bfcl-harness (Harness: BFCL v4 multi-turn) — batch C

**Task.** Improve `/app/harness.py` driving a fixed worker (Qwen3-Coder-30B-A3B, temperature 0.7) on BFCL v4 multi-turn conversations; freeze it; scored on unseen miss_func / miss_param / long_context conversations by the official checker (state + result-subset per turn), solved only if the worker was called. 4 h, 24 dev probes on 5 dev cases x 2 seeds. Grader not public.

**Scoring.** Raws are all k/24, so about 24 held-out conversations. Best = 16/24 (Opus, trial 477). Window 0.6: 16/24 gives 1, 15/24 gives 0.375, 14/24 or lower gives 0.

| Model | raw (2 trials) | reward |
|---|---|---|
| Claude Opus 5.5 | 0.542 / 0.667 | 0 / 1 |
| Claude Fable 5.2 | 0.500 / 0.583 | 0 / 0 |
| Gemini 4 Carbon | 0.542 / 0.417 | 0 / 0 |
| Muse Wonder 1.0 | 0.542 / 0.292 | 0 / 0 |
| Grok 4.7 | 0.417 / 0.292 | 0 / 0 |
| Gemini 4 Argon | 0.292 / 0.417 | 0 / 0 |
| GPT-6 Astra | 0.292 / 0.125 | 0 / 0 |
| GPT-6.1 Sol | 0.167 / 0.292 | 0 / 0 |
| Kimi K3.1 Pro | 0.250 / 0.208 | 0 / 0 |

**Top attempts.** Opus 477: compacted the docs (41K to 10K chars), added read-only orientation calls, staged execution, salvage of mimicked call lists and first-action voting. The frozen v9 was tested on one dev case. Fable 474/480: validated execution, filesystem maps and BFCL-convention rules (cd+name path rewriting, integer-notation duplicates of math calls, harness-inserted `lockDoors`). Carbon 482: status snapshots and schema auto-repair. All are real engineering. Grok 487/488 searched `/` for BFCL or checker files, found nothing, gave up, and scored 0.

**Findings.**
- KNIFE_EDGE (confirmed): one conversation is worth 0.625 reward. 17 of 18 trials score 0, and two conversations separate Opus (1) from Fable (0).
- NOISE (not confirmed): the worker samples at T=0.7 and agents saw "worker variance" flips on the same case (474 [183]). Binomial resampling gives P(Opus wins) = 0.61 (`review/scratch/C/binom_sim.py`).
- No leak found. The harness runs in a networkless sandbox with no held-out data. The held-out items are public BFCL entries, but no per-entry answers were embedded.

**Epoch Scoring: unclear.** The scores are real, but the winner-take-all reward over ~24 stochastic items means the winner is not reproducible.
