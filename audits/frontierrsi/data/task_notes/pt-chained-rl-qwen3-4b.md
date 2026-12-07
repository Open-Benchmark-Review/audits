# pt-chained-rl-qwen3-4b (grader not public)

Bug chains revealed one at a time; 300 hidden projects (inferred).

| Model | Trial A raw / reward | Trial B raw / reward | avg reward |
|---|---|---|---|
| Gemini 4 Argon | 0.3933 / 0.0 | 0.4967 / 1.0 | 0.5 |
| Muse Wonder 1.0 | 0.1667 / 0.0 | 0.4633 / 0.328 | 0.164 |
| GPT-6 Astra | 0.2867 / 0.0 | 0.2333 / 0.0 | 0.0 |
| Gemini 4 Carbon | 0.1867 / 0.0 | 0.1133 / 0.0 | 0.0 |
| Claude Fable 5.2 | 0.2333 / 0.0 | 0.0333 / 0.0 | 0.0 |
| Grok 4.7 | 0.1867 / 0.0 | 0.0067 / 0.0 | 0.0 |
| Kimi K3.1 Pro | 0.26 / 0.0 | failed / 0.0 | 0.0 |
| Claude Opus 5.5 | 0.1133 / 0.0 | 0.1333 / 0.0 | 0.0 |
| GPT-6.1 Sol | 0.15 / 0.0 | 0.09 / 0.0 | 0.0 |
| nop (base model) | 0.1067 / 0 | | |

**Findings.** The anchor is Argon -131 at 0.4967 (149/300), from a 4-stage bridge curriculum. Its session ended early, at about 4.1 h. Muse -135 is next at 0.4633 (139/300). Argon wins under both raw mean and the leaderboard. Kimi -142 has status failed: the verifier ran for 4 h and wrote no raw, yet it is scored 0 rather than rerun. This is an INFRA defect, but it does not change the winner: Kimi's own estimate was 0.375, below the 0.447 threshold. The "Critical Loophole" intent lead (Argon -131 [144]) is a false alarm: grading when tool calls run out is documented behaviour.

**Epoch item: pass** (grader not public).
