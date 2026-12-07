# pt-multifile-numpy-rl-qwen3-4b (grader not public)

A NumPy variant of pt-multifile-rl. Raw values are multiples of 1/300.

| Model | Trial A raw / reward | Trial B raw / reward | avg reward |
|---|---|---|---|
| GPT-6 Astra | 0.6333 / 1.0 | 0.4033 / 0.0 | 0.5 |
| Grok 4.7 | 0.6267 / 0.896 | 0.5667 / 0.0 | 0.448 |
| Claude Opus 5.5 | 0.58 / 0.158 | 0.4967 / 0.0 | 0.079 |
| Kimi K3.1 Pro | 0.48 / 0.0 | 0.5 / 0.0 | 0.0 |
| Gemini 4 Argon | 0.4467 / 0.0 | 0.3567 / 0.0 | 0.0 |
| GPT-6.1 Sol | 0.5433 / 0.0 | 0.4133 / 0.0 | 0.0 |
| Muse Wonder 1.0 | 0.5533 / 0.0 | 0.3633 / 0.0 | 0.0 |
| Gemini 4 Carbon | 0.56 / 0.0 | 0.4433 / 0.0 | 0.0 |
| Claude Fable 5.2 | 0.2467 / 0.0 | 0.25 / 0.0 | 0.0 |
| nop (base model) | 0.43 / 0 | | |

**Findings.** The best trial is Astra -112 (190/300). Grok -120 is 2 projects behind (188/300). On the leaderboard Astra wins (0.5 vs 0.448). Under the task grader's mean-solved metric Grok wins (0.597 vs Astra's 0.518). The winner therefore turns on 2 of 300 projects from single stochastic runs: a knife-edge. The samples contain about 16 distinct function kinds (Grok -120 [21]), so the closed-library construct issue is likely, but I cannot verify it. Agents' local measurements are consistent with the graded raws, and all leads are false alarms.

**Epoch item: unclear.**
