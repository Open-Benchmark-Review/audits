# pt-multifile-numpy-rl-qwen3-4b (v1.1, grader not public)

Anchor 0.545 shared by Kimi trial 220 and Carbon trial 244 (both 327/600). Base 0.43.
Window = 0.0545 raw = 16.4 projects of the 2-run mean. Rewards reproduce; all raws k/600 with 31 odd k (two 300-project runs averaged). Summary text in data.js states two hidden seeds + mean.

Task scores: Kimi 0.278, Carbon 0.25, Opus 0.202, Neon 0.196, Inkling 0.189, Argon 0.181. Eight trials lie within 0.5-0.545. Kimi's lead over Carbon rests on Kimi trial 221 (0.4967) sitting 1.9 mean-projects above the zero line (0.4905); 2 projects lower ties them. The knife-edge persists.

## 1. Grader
Cannot inspect. Rewards and granularity consistent with the stated 2-seed mean. No agent accessed /tests or seeds. No new defect visible.

## 2. Noise evidence
- Carbon trial 246 [216],[219]: 3 seeds of the hand-in on the 40 samples: ~57.5 (implied by the 53.3% mean) / 55.0 / 47.5% (base 42.5%). Only 3 runs, so no two disjoint 2-seed means.
- GPT-6 Astra trial 230 [834]: both seeds 20/40 on samples (base 17/40). Trial 231 [695]: two-seed mean 47.9% vs 35.0% local.
- Fable trials 213/215 graded 0.198/0.217, far below base; not examined for exact rehearsal.
Single-run spreads only (up to 10 points on 40 items). UNCLEAR.

## 3. Status of previous finding
The v1.0 evidence (Fable -119, equivalent runs 0.586 vs 0.436) concerned single-run scoring. In v1.1 the knife-edge winner remains (1.9 projects), but no direct evidence shows the same hand-in's 2-seed mean moving 2+ projects. Status: UNCLEAR (knife-edge plus statistical noise; does not meet the direct-evidence bar).

## 4. Top trials
- Kimi 220 (0.545): hand-in = candidate A (800 rows, 21 steps), one training run 26/40 on own holdout [384],[396]; others (D, E) failed or were worse. Legitimate.
- Carbon 244 (0.545): 3,000 generated rows from 69 makers; full 120-min run with seed 123 [198], then a 38-min seed-7 check [234],[252], then config changed (max_steps 22, temp 1.14) [254]: hand-in not exactly rehearsed. Legitimate.
