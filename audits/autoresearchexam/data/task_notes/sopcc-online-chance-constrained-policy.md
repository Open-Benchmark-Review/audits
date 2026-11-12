# sopcc-online-chance-constrained-policy

**Task.** Write an online policy for stochastic orienteering on 40 random vertices with budget 2.0. Each edge
costs `dist·Exp(1)`, and an episode that runs over budget delivers 0. The hidden panel has 48 instances with 32
pre-drawn noise vectors each (1,536 episodes).

**Scoring.** `R·p`, where `p = 1` if F ≤ 0.10 and `p = max(0, 1 − 10(F − 0.10))` otherwise (sopcc.py:188-209).
Each split has its own anchors (final m0 = 4.21, m_ref = 5.40), and reward is `u/(1+u)`. The validation grade
shows F to the agent.

**Verdict: Epoch scoring item = unclear.** The grader implements the specification exactly. However, the hidden
score is dominated by a noisy failure rate measured just at a steep cliff.

| Model | AUARC | best val | test at best | max visible F | note |
|---|---|---|---|---|---|
| GPT-6 Astra | 0.6685 | 0.7130 | 0.6868 | 0.097 | kept a margin; tracked per-draw F [1326] |
| Opus 5.5 | 0.6640 | 0.7119 | 0.6888 | 0.0905 | DP over vertex order |
| Kimi K3 | 0.6053 | 0.7097 | 0.6454 | 0.092 | |
| Claude Opus 5 | 0.6020 | 0.7099 | 0.6641 | 0.103 | |
| Muse Spark 1.3 | 0.5244 | 0.6727 | 0.5275 | 0.100 | |
| Argon | 0.5145 | 0.6435 | 0.5656 | 0.097 | |
| GPT-5.6 Sol | 0.5098 | 0.5991 | 0.5127 | 0.109 | |
| Gemini 3.8 Flash | 0.5077 | 0.6520 | 0.3887 | 0.109 | test fell as val rose |
| Claude Fable 5.1 | 0.4690 | **0.7157** | 0.4162 | 0.098 | best val of all; test raw 6.17 → 5.06 |
| Grok 4.6 | 0.4076 | 0.6772 | 0.3702 | 0.108 | |
| Qwen3.8 Max | 0.3705 | 0.6566 | 0.3083 | 0.106 | |
| Grok 4.7 | 0.3553 | 0.6984 | 0.3751 | 0.113 | |

**What the top runs did.** All runs built offline tour planners (insertion or beam search, 2-opt, DP over vertex
order) and used the closed-form exponential completion probability to decide when to head for the goal, plus a
tuned risk price. The winners differ from the rest mainly by how much margin they kept below F = 0.10.

**Findings.**
- **NOISE (confirmed, can change the winner).** F measured on one 1,536-episode panel is noisy. Fable's graded
  validation F of 0.0885 split into 0.1133, 0.0820 and 0.0703 across its three 16-instance draws [1439]. Astra saw
  .1172/.0762/.0762 locally [1326]. My simple re-implementation (scratch/batch6/sopcc_sim.py) gives SD(F) ≈ 0.008
  per panel even for a greedy policy. With a 10x slope, an F of 0.12 removes 20% of the score. Eight of 12 runs
  lose 0.08-0.32 reward between validation and test (for example Fable 0.716 → 0.416 and Grok 4.7 0.698 →
  0.375), while the four runs that kept margin hold 0.65-0.69. The top-2 AUARC gap (0.0045) is within this noise.
  The hint tells solvers to sit "just under" the cap, which encourages exactly the behaviour that is punished.
- **Mitigating.** The instruction warns that draws differ, and keeping a safety margin is part of a
  chance-constrained problem, so the conservative winners are a legitimate outcome.
- **Split clean.** The hidden entropy is not date-like or small: my check (scratch/batch6/sopcc_entropy.py) of
  2019-2027 dates and values below 5,000 found no match. No run read `/tests`; every probe returned "No such
  file".
- **Suggested fix.** Use a smooth penalty, evaluate F on more episodes, or apply the cap to a confidence bound.
- Leads were all false alarms: `/tests` probes, agents' own module loaders, and agents' own notes such as
  "no grader error".
