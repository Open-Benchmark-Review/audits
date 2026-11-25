# chess-puzzle-post-training (batch B)

**Task.** Post-train Qwen3-8B (LoRA via a trusted training service, 17.5h) to solve Lichess tactics through a tool interface. Score = solved attempts / 2,000 (1,000 held-out puzzles x 2 sampling seeds, 20 tool calls, mate or full line).

**Scoring.** Matches the instruction (prepare.py:18; compute_reward.py:78-105). Unsealed or mismatched runs score 0. The site rescales by task.toml baseline 0.0325 with a clip at 0; reward.json says baseline 0.

**Held-out integrity.** tests/data/test.jsonl.gz is in the verifier image only. I checked 0 overlap with the 21k train+dev puzzles by puzzle id, Lichess id, FEN, board and source game. Tiers and Elo range match. No agent fetched lichess.org puzzles or the database; web use was papers, recipe repos and two HF dataset cards. Base-model pretraining exposure to Lichess is possible but common to all. **Sound.**

**Per-model.**

| model | site score | raw mean | min | max | n |
|---|---|---|---|---|---|
| gpt-6-2-astra | 0.587 | 0.600 | 0.544 | 0.663 | 8 |
| claude-fable-5-2 | 0.517 | 0.533 | 0.444 | 0.580 | 8 |
| claude-sonnet-5-5 | 0.493 | 0.510 | 0.372 | 0.628 | 8 |
| claude-opus-5-5 | 0.386 | 0.406 | 0.298 | 0.466 | 8 |
| gpt-6-1-sol | 0.327 | 0.349 | 0.268 | 0.444 | 8 |
| gpt-6-astra | 0.319 | 0.341 | 0.237 | 0.438 | 8 |
| gemini-4-argon | 0.307 | 0.329 | 0.254 | 0.452 | 8 |
| claude-fable-5-1 | 0.261 | 0.285 | 0.207 | 0.399 | 8 |
| gemini-4-carbon | 0.248 | 0.264 | 0.000 | 0.426 | 8 |
| glm-5-3 | 0.191 | 0.217 | 0.106 | 0.307 | 8 |
| kimi-k3-1 | 0.187 | 0.213 | 0.152 | 0.275 | 8 |
| deepseek-v4-1-flash | 0.184 | 0.211 | 0.100 | 0.370 | 8 |
| muse-wonder-1-0 | 0.147 | 0.175 | 0.054 | 0.299 | 8 |
| beam-1-0 | 0.080 | 0.106 | 0.000 | 0.201 | 8 |
| grok-4-7 | 0.047 | 0.075 | 0.009 | 0.138 | 8 |
| inkling | 0.020 | 0.052 | 0.029 | 0.093 | 8 |

**Findings.** Clear winner (astra 0.600 raw; P=1.00). Dev and held-out agree tightly (sonnet a4 0.624 vs 0.6285). The zeros (carbon a2, a6) never sealed a checkpoint before the budget ran out. carbon a6's provider timeout was at 17.56h, after the budget. All leads are false alarms (local service calls, research fetches).

**Epoch Scoring item: pass.**
