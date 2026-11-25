# sql-replay — Epoch scoring item: PASS

**Task.** Write `/app/replay.py`, which turns a PostgreSQL change stream into a shorter DML script that reproduces the table state after each transaction. Each workload scores `min(1, max(0, ln(b/s)/ln(b/t)))`, where b is the size of the grouped baseline, s is the size of the normalized script, and t = floor(0.94 x shortest known replay). The reward is the mean over 12 held-out workloads (`tests/hidden/h01-h12`).

**Scoring.** The instruction matches `tests/grade.py:46, 541-546, 569-570, 831`. Each workload is gated by two deterministic runs (120 s, 2 CPU, 2 GiB), a DML rule check (the same `sqltext.py` as the dev harness), and a fingerprint of every table after every transaction. The metric is deterministic.

**Table (raw = site).** gpt-6-2-astra 0.619 · sonnet-5-5 0.312 · gpt-6-1-sol 0.298 · fable-5-2 0.287 · opus-5-5 0.286 · glm-5-3 0.283 · deepseek 0.265 · gpt-6-astra 0.259 · fable-5-1 0.222 · gemini-carbon 0.173 · muse 0.149 · grok 0.130 · gemini-argon 0.085 · kimi 0.067 · beam 0.041 · inkling 0.009.

**What the top attempts did.** gpt-6-2-astra a8 (0.785) built a 358 KB synthesizer that infers predicates, joins, window and aggregate expressions from the start snapshot. It verifies each candidate by replay and stress-tests on self-generated maximum-size streams. Its geometric-mean compression is 21.3x against a ceiling of 48.5x. The other models' best attempts follow the same approach with less coverage.

**Findings.**
- No confirmed defect.
- The held-out dumps, streams and best-known replays are only in `tests/`.
- The ceiling is the best known replay plus a margin. It is not saturated.
- 43/128 trials failed at least one workload gate (no `metric_value`). The cause is not visible in the traces, and the gates are the ones the instruction states.
- The winner's margin is about 8 standard errors (bootstrap 1.0).
- Leads were false alarms: agents' own `grade.py` copies and debug monkeypatching.
