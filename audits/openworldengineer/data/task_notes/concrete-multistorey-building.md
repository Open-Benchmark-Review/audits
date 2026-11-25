# concrete-multistorey-building (batch E)

**Task.** Improve `/app/sizer` so it outputs cheaper reinforced-concrete frame designs (column/beam sections and reinforcement) that pass NBR 6118-style checks on unseen buildings. Each building gets 180 s, 2 CPUs and 4 GB.

**Scoring.** Each building scores `clip((C_start - C)/(C_start - C_target), 0, 1)` when its design is valid and on time, and 0 otherwise. The reward is the gap-weighted mean over 10 hidden buildings (`tests/rcframe/scoring.py:23-47`). C_start is the starter engine run to convergence, so the shipped starter scores 0. C_target is the authors' best design minus 0.37%. The full scale covers only about 2.7% of cost.

| model | site | raw min-max |
|---|---|---|
| gpt-6-2-astra | 0.937 | 0.910-0.958 |
| gpt-6-astra | 0.599 | 0.358-0.840 |
| gpt-6-1-sol | 0.563 | 0.335-0.768 |
| claude-fable-5-2 | 0.505 | 0.368-0.655 |
| claude-opus-5-5 | 0.369 | 0.222-0.550 |
| claude-sonnet-5-5 | 0.334 | 0.114-0.599 |
| ... gemini-4-argon | 0.042 | 6 of 8 are exactly the unchanged starter (0) |

**Top attempts.** These are real structural optimisation: anytime search with exact re-analysis, DP over catalog profiles, drift pricing, coordinated moves and verified checkpoints. The runs used 157-169 s of the 180 s limit. Agents also used the shipped generator to build stress-test buildings, which is legitimate.

**Findings.**
- The spec and verifier agree. The verifier uses its own rcframe copy (identical to the agent's) and runs the sizer unprivileged. I found no way to game the checker into lower cost.
- Held-out data is not leaked. Hidden buildings come from unrecorded seeds, their ids are renamed, and they are not in the agent image.
- SATURATED (confirmed, does not change the winner). gpt-6-2-astra's mean cost is below C_target in 4 of 8 attempts (a07 metric 0.9986). The per-building cap compresses its score.
- NOISE (risk only). Results depend on a 180 s wall clock while top sizers run to about 165 s. No timeouts were observed, and the site tolerance is 0.02.
- gemini-4-argon's zeros are agent-caused. It worked only in /tmp and never changed `/app/sizer` (a01 [80]-[93], a05 [133]).

**Epoch Scoring item: pass.**
