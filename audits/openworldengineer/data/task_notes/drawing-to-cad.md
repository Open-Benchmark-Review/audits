# drawing-to-cad (batch E)

**Task.** Turn undimensioned multi-view DXF drawings into CadQuery programs. There are 60 hidden procedurally generated parts across 6 families.

**Scoring.** Each part scores the mean of `f(d_mean)` and `f(d_max)`, with a log curve from the starter distance d_B (median 1.26 / 5.8 mm) down to 0.005 mm. A part scores 1 if its re-drawn views match the input within 0.005 mm (`tests/write_reward.py:7-11,69-74`). The test copies of the kit and starter differ from the agent's only in comments.

| model | site | min-max |
|---|---|---|
| gpt-6-2-astra | 0.591 | 0.454-0.681 |
| gpt-6-astra | 0.438 | 0.378-0.496 |
| claude-fable-5-2 | 0.435 | 0.358-0.492 |
| gpt-6-1-sol | 0.425 | 0.379-0.469 |
| claude-opus-5-5 | 0.373 | 0.330-0.414 |

**Generator leakage.** None. `partgen.py` and the seeds are only in `tests/`. Seeds were drawn with `secrets.randbelow(10**9)` after the generator was frozen, and they exclude scan-to-cad seeds. The agent sees 30 dev part programs, which teach the families' grammar. That is the intended in-distribution generalisation. The grader runs every agent and part program as separate users with no access to /tests.

**Degenerate outputs.** Anything worse than the starter scores 0. R is sampled by area, so splitting faces cannot dilute its errors. T is sampled face by face, so a missing small feature still counts. The view check passes only drawing-identical solids.

**Findings.** No defects. Positions #2-#4 are within sampling noise. Lead hits are false alarms: the shipped `d2cgrade.py` and agents' own /tmp test directories.

**Epoch Scoring item: pass.**
