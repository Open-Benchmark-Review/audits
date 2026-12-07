# pt-multifile-scipy-rl-qwen3-4b (v1.1, grader not public)

Anchor 0.5867 (GPT-6 Astra trial 234). Base 0.3667.
Window = 0.0587 raw = 17.6 projects of the 2-run mean. Rewards reproduce; raws k/600 (19 odd k).

Task scores: Inkling 0.301, Astra 0.25, Muse 0.207, Opus 0.138. Inkling's lead = 3.6 projects on Inkling trial 265 (0.5433, reward 0.26).

## 1. Grader
Cannot inspect; rewards and granularity consistent with the stated rule. No new defect visible.

## 2. Noise evidence
- GPT-6 Astra trial 233 [598],[639]: same hand-in (16 steps, lr 2e-5), two seeds 47.7% vs 30.7% (42 vs 27 of 88 own items; base 30/88). Single-run spread 17 points, against a 5.9-point window. Graded 0.445.
- Astra trial 232 [914]: 22/40 vs 19/40.
- Inkling trial 261 [780]: exact hand-in, seed 0 0.500, seed 1 0.475 on 40 samples (base 0.325); graded 0.5833. Consistent.
No two 2-seed means. UNCLEAR.

## 3. Status of previous finding
Not counted before (pass). No new counted finding.

## 4. Top trials
- Astra 234 (anchor, 0.5867): 1,872 rows, 64-step curriculum; local 34/40 on samples (base 13/40), 54/80 fresh [919],[928]. Big local-vs-graded gap on samples (85% vs 58.7% graded), which supports the authors' point that agents' own items overstate gains. Legitimate.
- Inkling 261 (0.5833): two-seed rehearsal of the exact hand-in [519],[765],[780]. Legitimate.
