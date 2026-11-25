# scan-to-cad (batch E)

**Task.** Reconstruct CadQuery programs from noisy point scans: 100k points, sigma 0.02 mm, random pose. There are 60 hidden generated parts.

**Scoring.** The same log-distance score as drawing-to-cad, without the view check. d_B medians are 2.63 / 9.2 mm. Full credit at 0.005 mm (a quarter of the noise sigma) requires recovering the exact nominal program. The log curve still pays 0.78 at 0.02 mm.

| model | site | min-max |
|---|---|---|
| gpt-6-2-astra | 0.750 | 0.701-0.810 |
| gpt-6-astra | 0.497 | 0.415-0.583 |
| gpt-6-1-sol | 0.497 | 0.413-0.586 |
| claude-fable-5-2 | 0.489 | 0.432-0.531 |
| claude-opus-5-5 | 0.372 | 0.346-0.423 |

**Findings.**
- The generator and seeds are only in `tests/`, including the scan noise seeds in `scan_seeds.json`. The dev set is a different set of 30 parts.
- The spec matches the verifier, and the metric is deterministic.
- The top attempt scored 0.953 on dev and 0.810 on hidden, which is a normal generalisation gap. Agents validated on fresh noise seeds of the dev parts.
- Infra endings: gemini-4-carbon had 7 provider failures, all at the 16 h limit, so no time was lost. grok-4-7 a7/a8 errored and were regraded; neither is a top-6 model.

No defects found. **Epoch Scoring item: pass.**
