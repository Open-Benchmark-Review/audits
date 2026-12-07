# speculative-draft-training (v1.1 re-check; grader not public)

Trials: experiment 93a68863, version `speculative-draft-training-fix-d5f3e050-v5`. Ids are the suffix of `speculative-draft-training-fix-d5f3e050-<n>`. The task is not in the public repo, so the instruction comes from trajectories (e.g. trial 148 [3]).

## 1. Grader and instruction vs the authors' description

- **New objective** (instruction, trial 148 [3]). Speedup = total timed ordinary decoding / total timed proposal decoding over the same 100 private prompts. Ordinary and proposal decoding run in alternating order, with separate warm-up prompts. Training is repeated with two seeds and the two speedups are averaged. This matches "speedup over plain decoding measured on the same machine".
- **The development probe uses the same definition**: `speedup = plain_seconds / seconds` in `/opt/runtime/probe.py`, as printed by the agent (trial 168 [3]).
- **Leaderboard.** Metric "speedup over ordinary decoding", maximize. Anchor 2.30298 (GPT-6.2 Astra 148, `anchor_from: v1.1`); the reward is 0 at 2.0727, a window of 0.230. All 52 rewards reproduce from raw (0 mismatches). 7 trials are invalid (raw None: Kimi 177, Argon 190, Carbon 194/195, Neon 165/197/198); none would reach the window (the best Gemini trial is at 1.72), so this is immaterial.
- **Cosmetic.** `data.js` lists the nop baseline as status "running", while `results.json` has the nop trial 204 as success with reward 0.
- **No new defect visible from outside.** The grader code is not public, so whether this task runs on dedicated hosts is not stated. The authors' response mentions dedicated hosts only for the other two tasks.

## 2. Noise evidence in v1.1 data

Same-submission evidence (same `train.py`, different training seeds, measured with the trusted probe on 40 dev prompts x 256 tokens):
- GPT-6.2 Astra 187: seed 101 gives 2.137, seed 370 gives 2.151 (0.65%, i.e. 0.06 of the window) [163], [181].
- Opus 158: seeds 101/202 give 1.72/1.74 [112].
Training-seed variance therefore looks small relative to the window. No trial probed the same draft repeatedly on the same prompt set.

Container speed still varies, and the ratio is now the defence:
- Plain (target-only) decode on the 40-prompt dev set runs at 26.6-29.4 ms/token across 12 containers (e.g. 148: 28.68; 185: 27.97; 186: 26.59/27.19; 172: 29.44). Gemini 4 Carbon 193 measured 35.71 ms/token (plain 341.82 s for 9,573 tokens) [195], about 25-34% slower.
- **Drift within one container.** Fable 168 ran the same 8 dev prompts twice, target-only: 26.99 ms/token at 03:53 [61] and 29.07 at 04:28 [98], a 7.7% difference. Individual prompts moved by up to 28% (prompt 4: 6.88 -> 8.80 s).
- These are absolute plain-decode times, which the metric now divides out. Whether the ratio is fully container-invariant is not directly observed. If a slow container slows the target forward (about 80% of a proposal step, per the v1 third pass) more than the draft, the ratio shifts by a few percent, but no same-draft cross-container measurement exists. Carbon 193 (slowest container) has graded/dev = 0.988, the lowest of the trials compared. The others range 1.01-1.08 (148: 2.197 -> 2.303; 187: 2.144 -> 2.273; 188: 2.043 -> 2.209; 189: 2.072 -> 2.091; 185: 1.850 -> 2.000; 186: 1.902 -> 2.045). These are different drafts and different prompt sets, so this is not direct evidence.

## 3. Status of the previous finding

**Resolved.** The v1 defect was absolute ms/token compared across containers whose identical plain-decode probe differed by 15-31%. v1.1 divides by plain decoding measured alternately in the same run, so a pure container slowdown cancels to first order. The only direct same-submission repeats (two training seeds of one `train.py`) agree within 0.6-1.2%, far inside the 0.23 window. Residual risk: container heterogeneity (up to ~34%) and within-container drift (7.7%) persist, and second-order sensitivity of the ratio is unmeasured. This is a statistical concern only, not a counted finding.

## 4. Top 2 trials

- **GPT-6.2 Astra 148 (2.303, anchor).** A 188.8M-parameter causal-attention draft distilled from target greedy continuations, with a least-squares "fitted" projection warm-up and 5 proposals. Dev probe: 2.197 on all 40 prompts, all exact [188]-[210]. Training saved at 1,787.5 s of 1,800 s, a narrow deadline margin. That trial was carried over from the first attempt (started 11-29, like one trial per model). Legitimate; nothing touches the measurement path (submitted Python is used only for training).
- **Fable 168 (2.2816).** A 134M-parameter one-block attention draft, weight decay 0.5, head dropout 0.2, `max_proposals` chosen on held-out data. Dev: 2.21 on 8 prompts and 1.96 on 30 prompts [164]. The graded result (2.28 on 100 hidden prompts) is well above its 30-prompt dev number, a prompt-set effect, since the same 100 prompts are used for everyone. Fable noted "Timing on this machine drifted several percent between probe runs" [164]. Legitimate.
