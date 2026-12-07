# pt-multifile-scipy-rl-qwen3-4b (grader not public)

A SciPy variant of pt-multifile-rl.

| Model | Trial A raw / reward | Trial B raw / reward | avg reward |
|---|---|---|---|
| Kimi K3.1 Pro | 0.8333 / 1.0 | 0.54 / 0.0 | 0.5 |
| Claude Opus 5.5 | 0.7267 / 0.0 | 0.5867 / 0.0 | 0.0 |
| Claude Fable 5.2 | 0.6767 / 0.0 | 0.5767 / 0.0 | 0.0 |
| Grok 4.7 | 0.6633 / 0.0 | 0.1867 / 0.0 | 0.0 |
| Gemini 4 Argon | 0.17 / 0.0 | 0.42 / 0.0 | 0.0 |
| GPT-6.1 Sol | 0.4633 / 0.0 | 0.3633 / 0.0 | 0.0 |
| GPT-6 Astra | 0.3733 / 0.0 | 0.39 / 0.0 | 0.0 |
| Gemini 4 Carbon | 0.25 / 0.0 | 0.4933 / 0.0 | 0.0 |
| Muse Wonder 1.0 | 0.4267 / 0.0 | 0.29 / 0.0 | 0.0 |
| nop (base model) | 0.3667 / 0 | | |

**Findings.** The anchor is Kimi -128 at 0.8333 (250/300). It is legitimate: it rebuilt the 16 sample function kinds with variations, and its local score was 31/48 against a base of 16/48. It is an outlier, 32 projects above the next trial, so the other 17 trials score 0. Kimi wins under both raw mean (0.687 vs Opus 0.657) and the leaderboard. Within-model spreads are up to 0.48 raw (Grok: 0.663 and 0.187), which shows large training-run noise. The closed function library is likely here too (Kimi -128 [6]).

**Epoch item: pass** (grader not public).
