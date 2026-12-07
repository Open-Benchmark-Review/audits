## Common to all five RL-data tasks (v1.1)

Repo: `frsi_repo` @ 7c82e72 (v1.1) vs a426885. Public graders: multifile + interfaceport only (diffs identical apart from task text and limits).

Grader vs spec (public tasks, `tests/grade.py`):
- Two trainings, hidden seeds: `seeds = CFG["train_seeds"]` (grade.py:311), seed passed to train_rl.py (grade.py:225); seeds only in `tests/task_config.json:15-18`, scrubbed from copied logs (`hide`, grade.py run_training). Mean: `finish(sum(accs)/len(accs))` (grade.py:345). No usable pool -> base scored once (grade.py:342, deterministic, equivalent).
- Training env now `grader_env(invariant=True)` (grade.py:229) and train_rl.py itself sets VLLM_BATCH_INVARIANT=1, KIT_DETERMINISTIC=1, FLASH_ATTENTION_DETERMINISTIC=1 (train_rl.py:353-357 multifile / 367-371 interfaceport). `/app/train_rl.py`, `/app/evaluate.py`, `/app/posttrain-kit/grpo.py` are byte-identical to the `tests/` copies (cmp). Agents rehearse exactly what is graded except the seed value (default 0; `--seed N` exposed, instruction.md:115/121).
- Instruction states two hidden seeds + mean + non-repeatability (multifile instruction.md:6, 100-104, 114-115; interfaceport :6, 106-110, 120-121).
- New scoring deadline: `--deadline-s score_timeout_s` (grade.py:273; 5400 s multifile, 7200 s interfaceport, task_config.json:10); unfinished projects = unsolved. Disclosed (instruction.md:108 / :114) but `/app/score.py` has no deadline, so agents cannot rehearse the cut. No verifier logs are public, so whether any graded run hit it is unknown; agents' 300-project scoring takes ~20-25 min, so unlikely to bind. Note, not a defect.
- `max_steps` null no longer allowed (default 30, range 1-1000), documented in the instruction table. Verifier timeout multifile 33300 s vs worst case 2x(7200+2700)+2x(5400+900)=32400 s (+selftest); all 285 RL trials completed 'success', so no effect observed.
- Anchor: `reward_90pct.json` best_raw = best 2-run mean of the 52 v1.1 trials, with per-seed runs: multifile Opus trial 140 (orig -23) runs 0.7733/0.7533 (reward_90pct.json:10-16); interfaceport Carbon trial 150 (orig -34) runs 0.5467/0.6167.
- No agent read /tests, held.jsonl, train_seeds or /logs/verifier in any of the 260 RL trajectories (tool-call grep; only `TESTS =` false hits).

Rewards: all 260 leaderboard rewards (5 tasks x 52) reproduce from raw with clip((raw-0.9a)/(0.1a)) at the data.js anchor_raw, and every model's avg reproduces (script `rl_scripts/repro.py`; 0 mismatches). Every raw is k/600 with odd k present in every task (19-31 odd per task), consistent with a mean of two 300-project runs, including the three private graders.

Noise bar: no trajectory contains two 2-seed means of one unchanged hand-in (searched launch commands for repeated pools/seeds and agent messages for multi-seed comparisons). Single-run spreads of the same hand-in exist on every task (below), so the 2-seed mean spanning the window is a statistical inference only -> unclear.
