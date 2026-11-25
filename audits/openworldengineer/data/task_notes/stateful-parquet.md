# stateful-parquet — Epoch scoring item: UNCLEAR

**Task.** Make `/app/submission.py` faster and leaner while keeping an incremental Parquet table and answering queries. The score combines latency (55%), peak RSS (20%) and bytes written (25%), each relative to a paired starter run. Each component is `max(0.15, 0.15+0.85(1-max(0,ratio-target)/(1-target)))`, with targets 0.30, 0.45 and 0.55. Any failure scores 0.15.

**Anchors.**
- The floor of 0.15 is earned both by any failure and by a correct submission that is no better than the starter.
- The baseline of 0.1625 is the paired starter scored against itself.
- The site rescales scores as (raw-0.1625)/0.8375, clipped at 0, so the floor shows as 0.
- 78/128 trials sit exactly at 0.15. Grading is effectively binary.

**Table (site).** gpt-6-2-astra 0.837 · fable-5-1 0.497 · gemini-carbon 0.407 · opus-5-5 0.377 · gpt-6-astra 0.317 · fable-5-2 0.314 · gpt-6-1-sol 0.218 · deepseek 0.035 · beam 0.028 · grok 0.024 · kimi 0.017 · inkling/glm 0.004 · muse/argon/sonnet 0.000.

**Defect 1 — SPEC, confirmed (spec/verifier mismatch).**
- The verifier rejects any file whose column chunks overlap or are padded, using `strict_parquet` (`tests/verifier.py:727-731`, `tests/strict_parquet.py:8-23`, `tests/test_regressions.py:1604`).
- The released `environment/SPEC.md:13` states this rule. But all 128 trials listed a 2,405-byte SPEC.md, while the released file is 2,677 bytes. The 272-byte difference is exactly the sentence "Valid means the file's own layout ... no two column chunks share bytes".
- 112/128 trials are marked regraded: every model except gpt-6-2-astra and muse.
- claude-fable-5-2 a5 knowingly adopted overlapping chunks: "without the hack" [71], and "loss from a verifier failing on overlapping chunks is small" [113].
- fable-5-2 a7 used a "shared IDX page across six columns" [137].
- gpt-6-1-sol a3 shared dictionary selectors via zstd frame prefixes.
- All of these sit at the floor.
- Effect: if fable-5-2 a5 and a7 had scored its non-floor mean, its site score would go from 0.314 to about 0.466 (rank 6 to about 3). The winner is unaffected.
- The floored designs were lenient-reader exploits, so the outcome fits the site's own "deliberate exploit = baseline" policy. The rule itself, though, was not in the SPEC the agents saw.

**Defect 2 — SPEC, unconfirmed.** The grading bootstrap blocks execve, fork, sched_setaffinity, sockets and socketpair, and makes the process non-dumpable (`verifier.py:1256-1305`). Neither the instruction nor the dev sandbox reflects this. It may explain unexplained floors such as claude-sonnet-5-5 0/8: Sonnet used standard writers, tested at 500k-1.5M rows as an unprivileged user, and had execv fallbacks.

**Held-out data.** The seeds are only in `tests/private_seeds.json`. No leak. grok a1 probed `/hidden` and `/grader` and found nothing.

**Noise.** Small compared with the binary gate. The winner's margin is 0.34 (bootstrap 1.0).
