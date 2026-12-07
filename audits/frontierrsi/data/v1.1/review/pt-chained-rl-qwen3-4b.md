# pt-chained-rl-qwen3-4b (v1.1, grader not public)

Anchor 0.3717 (GPT-6.1 Sol trial 160). Base 0.1067.
Window = 0.0372 raw = 11.2 projects of the 2-run mean. Rewards reproduce; raws k/600 (30 odd k).

Task scores: Sol 0.25; every other model 0. The anchor is an outlier: next trial (Neon 145, 0.3067) is 19.5 projects lower and 8.4 below the zero line (0.3345). 51 of 52 trials score 0.

## 1. Grader
Cannot inspect; consistent with the stated rule. No new defect visible.

## 2. Noise evidence
- Sol trial 133: hand-in = 4,672-row pool, 12 steps. Seed 37 gave 27/44 and seed 83 gave 32/44 (base 10/44) [585]. Same pool continued to 14 steps scored 0/44 [593]. A same-seed (37) repeat of the same pool reproduced the first 64 transcripts exactly [657],[667], diverged at batch 3 [675], and degraded to 0/32 training reward by step 9 [756]; it was never held-out scored. Graded 0.15 (base 0.1067). Strong qualitative evidence of same-seed nondeterminism and collapse, but no evaluated 2-seed means.
- Sol trial 160 (anchor) [799],[862]: byte-identical pool/config [674], seeds give 26/42 vs 20/42 and 7/10 vs 6/10 (base 2/10). The hand-in then switched to 24 steps [939], which was rehearsed on one seed only.
UNCLEAR.

## 3. Status of previous finding
Not counted before (pass). No new counted finding.

## 4. Top trials
- Sol 160 (0.3717): 2,209 own variants, 24-step curriculum; two-seed check at 16 steps; final 24-step choice based on 6/8 vs 2/8 on extra cases [939],[943]. Legitimate.
- Neon 145 (0.3067): 2,300 projects from 100 own domains; held-out val set of 15 domains [327]. Legitimate.
