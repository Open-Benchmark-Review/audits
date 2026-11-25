# parametric-cad-reconstruction (batch E)

**Task.** Write a converter from calibrated drawing packs (PNG views and sections) to STEP solids, including twist/bend edits. It is graded on 6 unseen specimens, one per public example class, with 3 requests each.

**Scoring.** `sqrt(IoU * oriented coverage) * feature recall` (SPEC.md:30-40, `tests/geometry.py:23-26,127-194`). The baseline 0.097787 is what you get by copying the class's public reference (inkling a4 graded exactly that). The site rescales attempts against that baseline.

| model | site | raw min-max |
|---|---|---|
| gpt-6-2-astra | 0.955 | 0.837-0.988 |
| claude-fable-5-2 | 0.838 | 0.691-0.911 |
| gpt-6-1-sol | 0.666 | 0.355-0.949 |
| gemini-4-carbon | 0.636 | 0.514-0.887 |
| gpt-6-astra | 0.616 | 0.356-0.811 |
| claude-opus-5-5 | 0.501 | 0.011-0.873 |

**Findings.**
- SATURATED. The winner averages 0.959 raw, against an exact-answer ceiling.
- NOISE. The site tolerance is 0.07, and the 900 s / 4-CPU builder limit makes partial outputs depend on timing. claude-opus-5-5 a1 scored 0.011 after 840-900 s builds in development, which most likely means limit failures. Those limits are stated to the agent, and this is unconfirmed.
- The held-out packs and targets are in the private archive only. Leads are false alarms (agents' own /tmp/deploy*/tests directories).

**Epoch Scoring item: pass.** The defects only move low-ranked models or the winner's headroom.
