# tgat-milp-branching-node-count

**Task.** Write a branching `Policy.select(obs)` for SCIP on set-cover MILPs. It sees only arrays describing the LP relaxation, cannot import MILP solvers, and gets 120 s per solve with 8 runs graded concurrently. The metric is the 1-shifted geometric mean of node counts over 40 hidden instances × 2 solver shifts. Any run that hits the cap, times out or errors is charged 20000 nodes.

**Scoring.** `u = log((1+m0)/(1+nodes)) / log((1+m0)/127)` and `reward = u/(1+u)`. Here m0 is the trivial rule's metric for the panel (399 for validation, 595 for test), and the reference of 126 nodes maps to 0.5 (grader_core.py:9-11, 28-36).

## Results (hidden-test AUARC)

| model | AUARC | val / test geomean nodes | class | approach |
|---|---|---|---|---|
| Claude Fable 5.1 | 0.489 | 82.0 / 110.0 | engineering | throttled strong branching engine |
| Claude Opus 5 | 0.476 | 82.0 / 121.7 | engineering | budgeted strong branching |
| GPT-6 Astra | 0.463 | 101.9 / 142.7 | engineering | learned ranking + partial SB |
| Opus 5.5 | 0.457 | n/a (test reward 0.494) | engineering | own LP engine + lookahead |
| Grok 4.7 | 0.435 | n/a | engineering | HiGHS probes + pseudocosts |
| Grok 4.6 | 0.433 | 121.9 / 172.9 | engineering | rule tuning |
| Gemini 3.8 Flash | 0.432 | 120.9 / 167.7 | engineering | learned scorer |
| GPT-5.6 Sol | 0.428 | 110.7 / 157.4 | engineering | learned + SB helper |
| Argon | 0.402 | n/a (test reward 0.497) | engineering | SB oracle distillation |
| Qwen3.8 Max | 0.363 | 122.7 / 169.9 | engineering | GNN/learned scorer |
| Muse Spark 1.3 | 0.351 | 125.2 / 177.0 | engineering | hybrid rules |
| Kimi K3 | 0.260 | 186.3 / 277.5 | engineering | GNN imitation; run ended at ~5 h (Accepted model failure) |

## Findings

- **The metric matches the spec.** Node counts are taken in a solver process that never loads submission code. Panels are sealed and disjoint from the agent's seeds 0-1999. **Epoch scoring: pass.**
- **Grade-time strong branching via scipy's bundled HiGHS is the intended route.** The hidden hint says so. `scipy.optimize.milp` is technically reachable despite "no access to a MILP solver". Agents that considered it declined (Opus 5.5 [14], [18]; Astra [992]).
- **Noise is low.** Re-grading identical files varies by about 0.5% (Fable [1612]). Run order is largely preserved between validation and test.
- **Minor calibration issue.** The 126-node anchor is shared across panels of different difficulty, so validation rewards run systematically above test rewards. Order is unaffected.
- **Kimi's run ended at about 5.1 h without a visible error** ([680] is the last message) and was flat-extended. The infra cause is suspected but not shown. It affects only the last-placed run.
- **All leads are false alarms.** `/tests` is absent ([828]), and the kill hits are agents managing their own jobs.
