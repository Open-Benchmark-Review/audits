# dbf-aircraft-design (batch E)

**Task.** Design one small electric aircraft as a JSON file: airframe, structure, mechanisms, autopilot parameters and loads. A fixed autopilot flies it in a private simulator through 34 hidden flights (M1 laps, M2 cargo, M3 drops). The agent reaches the simulator only through 7 budgeted tools over HTTP (`tools:8737`).

**Scoring.** `min(1, (0.4 M1 + 0.3 M2 + 0.3 M3) * min(6.5/RAC, 1.5, 1+M2+M3))` (`tests/grade.py:10-18`, the same as instruction.md:7-9). The baseline 0.22733 is the starter design. The site rescales each attempt as `(raw-0.22733)/0.77267`, clipped at 0.

| model | site | raw mean (min-max) |
|---|---|---|
| gpt-6-2-astra | 0.930 | 0.946 (0.852-1.0) |
| gpt-6-astra | 0.715 | 0.780 |
| claude-fable-5-2 | 0.714 | 0.779 (0.650-1.0) |
| gpt-6-1-sol | 0.571 | 0.668 |
| claude-opus-5-5 | 0.425 | 0.555 |
| grok-4-7 | 0.000 | 0.033 (5 zeros) |

**Findings.**
- The simulator is sealed. It lives in a separate compose service, and the agent image copies only `app/`. The server exposes only health, status and the 7 tool routes, and enforces budgets under a lock (`server.py:99-116`). grok-4-7 a05 [230] probed `/v1/reset` and `/v1/budget` and got 404, with no gain. No agent got the simulator code or went over a budget.
- The public `kit/cad` and autopilot code is byte-identical to the verifier's copy apart from the canary header.
- The baseline anchor is verified: beam-1-0 a1 and inkling a8 both graded exactly 0.2273304.
- SATURATED (confirmed, does not change the winner). Three attempts hit the 1.0 cap, with uncapped totals of 108.8-111.3. The uncapped means keep the #2/#3 order (81.4 vs 79.9).
- Grading is deterministic: the suite is fixed and the sensor seeds are fixed.

**Epoch Scoring item: pass.**
