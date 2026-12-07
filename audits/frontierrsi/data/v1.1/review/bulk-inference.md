# bulk-inference (v1.1 re-check)

Repo: `frsi_repo` at 7c82e72 (v1.1) vs a426885. Leaderboard: `frsi/v11/data.js`. Trials: experiment 93a68863, task version `bulk-inference-fix-49e293eb-v8`. Trial ids below are the suffix of `bulk-inference-fix-49e293eb-<n>`.

## 1. Grader and instruction vs the authors' description

What the authors say is implemented:
- 10,000 held-out requests: `tests/grade.py:32` (`REQUEST_COUNT = 10_000`), checked at `:282-285`; `tests/holdout_prompts.json` has 10,000 distinct prompts and 373,280 output tokens (3,334 x16, 3,334 x32, 3,332 x64); no overlap with the 100 sample prompts.
- Median of 3 timed runs: `grade.py:30` (`RUNS = 3`), loop `:309-318`, median `:323`, metric `output_tokens / median` `:333`. The 1-hour cap applies to the sum of the 3 runs (`:312`, `:317`). Instruction `instruction.md:11` matches.
- Dedicated machines: `task.toml:39-41` (`[environment.kwargs] timing_sensitive = true`). The verifier still runs in the agent's container (`task.toml:26`, `environment_mode = "shared"`), so agent-side timings in v1.1 are on the same dedicated host as the grade. README (7c82e72) lines 64-67 say Oddish drops these options if a trial is moved off Thunder. Whether any trial was moved cannot be checked from public data.
- Isolation of runs: the grader kills agent processes before grading (`grade.py:276,289`, `grade_task.sh` pkill). Before run 1 it deletes agent files in `/home/agent`, `/tmp`, `/var/tmp`, `/dev/shm` and makes `/app/runs` root-only (`:165-188`). Each run gets a fresh HOME, with cache variables unset (`:226-234`). Between runs it kills processes, removes SysV IPC objects, and deletes every agent-owned path created or changed since the stamp (`:104-162`, `:191-194`).

Reward: `reward_90pct.py:38-43` (maximize: clip((raw-0.9b)/(0.1b))), with b = 17421.798 (`reward_90pct.json`). This anchor is 21.426 s on the held-out set; the reward reaches 0 at 15,679.6 tok/s (23.807 s), a window of 2.38 s. All 52 leaderboard rewards reproduce from raw with this rule (0 mismatches; script `review_inf/scripts/tasks.py`).

Possible new defects (none confirmed):
- **Cleanup coverage gap (theoretical).** `clear_development_files` covers four roots plus `/app/runs`. `remove_agent_changes` uses `find -xdev` over `CLEAN_ROOTS` (`:33`, `:136`), so an agent-writable separate mount outside those roots (e.g. `/logs/agent`) would survive between runs. No top trial wrote outside `/app/submission`: Neon 265 ships a precompiled cubin inside `/app/submission` (allowed by instruction.md:11), and Astra 238 deleted its `.dev` dir (trial 238 [83]). Not exploited, so it does not count.
- **Anchor provenance.** `reward_90pct.json` `best_source` says the anchor (trial 265, Gemini 4 Neon) is a "copy of 5df32e48 trial -71, re-graded on v7". The first attempt of each model (one trial per model, started 11-29) appears to be carried over from another experiment and re-graded. The task version in the leaderboard is v8 while the anchor is a v7 grade, apparently because v8 only adds the fixed anchor. The instruction in trial 265 [1] is the v1.1 text. The original grade of that submission is not public, so any re-grade spread is not observable. This is a provenance note, not a defect.
- **Invalid Neon 245 (unclear lead).** Trial 245 is graded invalid (raw None). In-trajectory, its final file (unchanged after [168]; `ls` at [177]) ran 6 fresh-HOME 10k runs via run_candidate.py, all 10,000/10,000 exact, at 18.36-18.61 s (trial 245 [176]). That is about 20,100 tok/s, above the anchor. The verifier's failure reason is not public. A held-out token mismatch (its cuBLASLt algorithm choices were verified only on its own replayed workloads) is a plausible legitimate cause, so this is not a confirmed false negative. If it were a false negative, it would re-anchor the task.

## 2. Noise evidence in v1.1 data

Agents in v1.1 time their final, unchanged file 3 times on a 10k replay of the sample prompts (100 x 100, 371,200 tokens), mostly with fresh processes and fresh HOME, on the same dedicated host:

| trial (model) | agent 3 runs (s) | spread | graded (s) |
|---|---|---|---|
| 238 (GPT-6.2 Astra) [82] | 22.166, 22.192, 21.924 | 1.2% | 22.945 |
| 237 (Astra) [84]-[85] | 22.029, 22.149, 22.521 | 2.2% | 23.413 |
| 262 (Astra) [83] | 22.328, 22.006, 22.048 | 1.5% | 23.224 |
| 236 (Astra) [92] | 22.072, 22.480, 22.646 | 2.6% | 25.148 |
| 245 (Neon) [176] exact / var | 18.50, 18.36, 18.47 / 18.44, 18.61, 18.43 | 0.8% / 0.9% | invalid |
| 232 (GPT-6.2 Sol) [99]-[101] | 30.07, 29.19, 29.14 | 3.2% | 30.616 |
| 233 (Sol) [105]-[107] | 29.03, 29.00, 29.84 | 2.9% | 30.054 |
| 260 (Sol) [128]-[129] | 25.36, 24.46, 24.41 | 3.9% | 26.106 |

Each graded time is 373,280 / raw.

- Same-file single-run spreads are 0.8-3.9%, i.e. at most about 0.36 reward between the fastest and slowest single run. The grade is a median of 3, which narrows this further. None span the 10% window. The old finding (Opus's same file at 4.38-4.81 s against a 0.465 s window) does not reproduce at the new scale.
- Graded times are 3.5-12% slower than the agents' replay medians (Astra 236: 22.48 -> 25.15 s). The replay is not the held-out workload: it repeats 100 prompts and has different length mixes. Neon's own data shows that workload shape alone moves its time by 10% (EXACT_10K 21.23 s vs VARYING_10K 23.25 s, trial 265 [211]). These offsets are therefore not evidence of grading noise.
- Top trial 265 (anchor): final V6 timed once per workload, 21.233 / 23.251 s ([211]); graded 21.43 s.

## 3. Status of the previous finding

**Resolved.** The window is now 2.4 s on a ~21-25 s run (was 0.47 s on 4.2 s with 1.2 s of import). Direct same-file, same-host repeats show at most 3.9% spread per single run, and the grade takes the median of three. No evidence spans the window. The winner (Neon, via the anchor trial) is not threatened by any observed repeat spread. Neon 245's unexplained invalid grade is a separate, unclear lead (no failure reason is public).

## 4. Top 2 trials

- **265 (Gemini 4 Neon, 17,422 tok/s, reward 1).** Custom NVRTC/CUDA-graph engine with a precompiled cubin in `/app/submission`. It benchmarked on its own 10k workloads with fresh run_candidate processes. It wrote nothing outside `/app/submission` that the program reads. No cross-run caching found. Legitimate.
- **238 (GPT-6.2 Astra, 16,268 tok/s, reward 0.338).** Length-bucketed batching with CUDA graphs. Fresh-HOME 3-run check; it deleted `.dev` and `_measure.py` before finishing ([81], [83]). Legitimate.
