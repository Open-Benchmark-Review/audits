# separated-prefill-and-decode (v1.1 re-check)

Repo 7c82e72 vs a426885. Trials: experiment 93a68863, version `separated-prefill-and-decode-fix-da9528f0-v9`. Ids are the suffix of `separated-prefill-and-decode-fix-da9528f0-<n>`.

## 1. Grader and instruction vs the authors' description

- **Dedicated machines.** `task.toml:34-36` sets `[environment.kwargs] timing_sensitive = true`. The verifier is still `environment_mode = "shared"` (`task.toml:22`), so the agent's own runs happen on the same dedicated host as grading. As with bulk inference, Oddish drops the option if a trial is moved off Thunder (README:64-67), and this cannot be checked.
- **Measurement count unchanged.** `tests/grade.py` is byte-identical between the two versions (not in the diff). It runs a warm-up (`:68`), then 2 seeds x 4 workloads x 5 reps = 40 streams (`:39-41`, `:72-93`), and takes the mean (`:92`). The new instruction paragraph (`instruction.md:19`) only documents this. The README's "mean of 40 runs" is not a change.
- **New: the policy runs in an unprivileged worker process.** See `environment/runtime/policy.py` (new `RemotePolicy`, JSON-over-pipe; `match` statements forbidden) and `policy_worker.py:1-70`. `grade_task.sh` now makes `/tests` root-only. This is a security change; it adds a small per-call IPC cost that is the same for every submission. All 51 leaderboard trials with a raw value were valid; Muse 179 had none. `PROTOCOL` was renamed (`measurement_protocol.py:13`).
- **Reward.** The rule is minimize, b = 3.70488 (Opus 203, `reward_90pct.json`): the reward is 0 at 4.11653 s, a window of 0.4117 s. All 52 rewards reproduce from raw (0 mismatches).
- **No new defect found.** The anchor comes from the leaderboard run itself (trial 203 graded on v8, relabelled v9 when the anchor was fixed).

## 2. Noise evidence in v1.1 data (same final file, same dedicated host, the grader's own code)

| trial | graded (reward) | agent same-file measurement | as reward |
|---|---|---|---|
| Opus 203 (anchor) | 3.7049 (1.00) | own runner, 8 seeds x1: mean 3.7447 (3.719-3.772) [87]. `evaluate_pipeline` 2 seeds x5: 3.8564 / 3.8629, or 3.7993 over 8 runs without the first-run-in-process penalty that the grader's warm-up absorbs [90]. File identity confirmed [91] | 0.90 / 0.77 |
| Fable 185 (#2 trial) | 3.7241 (0.95) | `evaluate_pipeline` 4 seeds x5 = 20 runs: 3.8985, or 3.930 excluding the first run [55]. Own bench, 12 seeds x1: 3.8183 [72]. File identity [59] | 0.53 / 0.45 / 0.72 |
| Fable 200 | 3.8106 (0.74) | own harness (grader's run_trace), 20 runs: 3.9052 (3.793-3.987) [60]. `evaluate_pipeline` 5 runs: 3.878 [65] | 0.51 / 0.58 |
| Fable 195 | 3.8083 (0.75) | 20 runs, 3.797 ("quiet machine"); 3.85 interleaved [116] | 0.78 / 0.65 |
| Astra 165 | 3.7767 (0.83) | 8 seeds x5 = 40 runs with the grader's run_trace and validate_measured_trace: 3.8013 [56]-[61] | 0.77 |

- Single-stream spread is much smaller than in v1. In v1 one run of one schedule went from 3.83 to 5.94 s. In v1.1, Opus 203's 8 runs span 3.72-3.77 s, Astra 165's 40 runs span 3.75-3.90 s, and Fable 200's 20 runs span 3.79-3.99 s.
- The agent environment is slower than the grade in 5 of 5 compared trials (offsets +0.6% to +5.5%). This is consistent with the authors' point that the grader's environment is cleaner (agent processes are killed before grading). It is not proof of grader noise.
- **Largest same-file gap.** Fable 185 measured 3.724 graded against 3.899-3.930 on 20 grader-path runs, a gap of 0.17-0.21 s, i.e. 42-50% of the window (reward 0.95 vs 0.45-0.53). Fable itself reported "runs vary by roughly ±0.1-0.2 s with CPU speed" [75], and Fable 200 reported "batch means 3.80-3.91 s depending on CPU speed at the time" [66]. Within one trial, batch means of the same file differ by up to 0.08 s (Fable 185: 3.899 vs 3.818), about 20% of the window.
- **Anchor.** The anchor's same-file means are 1.1-2.6% above its grade (10-28% of the window). In v1 the anchor's own 200-run mean was 9.2% off, about 91% of the window.

No direct evidence that the same submission, measured the grader's way, gives results spanning the 0.41 s window. The largest same-file discrepancy is about half the window, it was measured in the slower agent environment, and it is one-sided.

If one did apply Fable 185's agent-side mean only to that trial, Fable's task score would fall 0.801 -> 0.69 and GPT-6.2 Astra (0.723) would take first. That counterfactual is not legitimate under the rubric: it uses agent-environment numbers for one trial while every compared trial is slower in the agent environment.

## 3. Status of the previous finding

**Unclear (no longer counts).** The v1 evidence (the anchor's same-file mean 9.2% off its single timing) does not reproduce: the anchor is now within 1-3% of its own agent-side means. Residual same-file gaps of up to ~0.5 window exist (Fable 185) but do not span the window. The rubric's bar is not met. The dedicated-host change and the slower-than-grade agent environment leave the size of the grader's own run-to-run variance unobserved (no submission was graded twice).

## 4. Top 2 trials

- **Opus 203 (3.7049, anchor).** Hard-coded per-GPU action sequence for the canonical workload pattern (`is_canonical`), with a generic fallback; no cross-GPU transfers; decodes serialized across GPUs [86]-[92]. It relies on the public workload generator's fixed pattern. This is the same "offline schedule" construct rejected in v1, still within the rules. No exploitation of the measurement found.
- **Fable 185 (3.7241).** Fixed GPU roles, and it assumes all requests have arrived by 0.62 s [75]. Same construct; legitimate.
- Seen elsewhere, not in the top 2: policies that busy-wait inside `plan()` to throttle the runtime's polling loop and reduce GIL contention (Opus 186 `'spin': 400000` [38]; Fable 199 [44]). This stays within the 100 ms per-call limit. It is a measurement-environment trick, but legal under the instruction.
