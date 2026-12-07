# pt-multifile-rl-qwen3-4b (public grader)

**Task.** Same as the interfaceport task, except the hidden set is 300 bug-fixing projects (75 per level, easy to expert) and there are 40 samples.
**Scoring.** Raw = solved/300. Leaderboard uses best_raw 0.8267 (Grok -125), so the zero threshold is 0.744. The instruction is unchanged between f732544 and 99b9ffc and does not mention the relative rule.

| Model | Trial A raw / reward | Trial B raw / reward | avg reward |
|---|---|---|---|
| Kimi K3.1 Pro | 0.8 / 0.677 | 0.7833 / 0.475 | 0.576 |
| Grok 4.7 | 0.6333 / 0.0 | 0.8267 / 1.0 | 0.5 |
| Claude Opus 5.5 | 0.8167 / 0.879 | 0.1467 / 0.0 | 0.44 |
| Claude Fable 5.2 | 0.77 / 0.314 | 0.0867 / 0.0 | 0.157 |
| Gemini 4 Argon | 0.6033 / 0.0 | 0.62 / 0.0 | 0.0 |
| GPT-6.1 Sol | 0.6567 / 0.0 | 0.6867 / 0.0 | 0.0 |
| Muse Wonder 1.0 | 0.6267 / 0.0 | 0.6133 / 0.0 | 0.0 |
| GPT-6 Astra | 0.6233 / 0.0 | 0.6367 / 0.0 | 0.0 |
| Gemini 4 Carbon | 0.66 / 0.0 | 0.6467 / 0.0 | 0.0 |
| nop (base model) | 0.5433 / 0 | | |

**Top attempts.** Grok -125 (0.8267) extracted the correct implementations of the samples' 73 functions and injected one-edit bugs. Opus -126 (0.8167) used 9990 rows, including bug projects whose visible tests all pass, at 128 episodes per step. Kimi -129 and -130 (0.80, 0.7833) used generated curricula. The winner is Kimi under both the leaderboard and the raw-mean metric.

**Findings.**
- *Construct (confirmed by data).* The held set is assembled from a closed library of 78 functions, and 73 of them appear in the samples. Of the held function instances, 96% have a name that appears in the samples and 47% have a byte-identical docstring. 14 sample module files appear byte-identical inside held projects, and 240 of 300 held projects use only names found in the samples. Teachers trained on these same functions (Grok -125 [24], Grok -124 [156]). This is allowed ("same distribution"), but the score partly measures memorising the library.
- *Noise / possible false negative.* Opus -115 rehearsed its exact hand-in in a full 2-h run and scored 0.829 on its own items, but was graded 0.1467. Fable -123 rehearsed its exact pool and config (max_steps 35) and scored 0.75 on items that include the 40 real samples, but was graded 0.0867. Both graded scores are far below the untrained base (0.5433). If Opus -115 had scored at least 0.767, Opus would win the task. I cannot confirm whether this is a stochastic collapse or a grader-side issue.
- Margins: the top four trials are within 13 projects, but the winner is robust to perturbing the anchor.

**Epoch item: unclear.**
