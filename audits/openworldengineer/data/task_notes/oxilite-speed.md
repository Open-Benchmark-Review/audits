# oxilite-speed (batch C)

**Task.** Make oxilite (a Rust SPARQL store on SQLite) load cheaper, store smaller and answer queries with less work under Cachegrind, with every answer unchanged. Graded on private BSBM data (2,000 products vs 1,000 in dev, with rewritten namespaces and hosts) and 28 private query groups.

**Scoring.** G = 0.1 n(load,25) + 0.1 n(size,8) + 0.8 mean n(group,10); reward = clip(0.1 + 0.9 G/0.76556, 0.1, 1). Any wrong item, W3C regression, id-uniqueness failure, invalid store or resource overrun gives 0.1. The verifier matches the instruction (instruction.md:5-11; tests/kit/oxv/grade.py:42-89; measure.py:311). Cache geometry is pinned (common.py:52-53).

**Anchors.** floor = baseline = 0.1, so failure equals doing nothing; the site rescales this to 0, i.e. (raw-0.1)/0.9. This also means EARLY_FINDINGS #1 is incomplete: 10 tasks, not 4, have scores != raw (every task with baseline > 0). G_C is an estimate exceeded routinely on the larger hidden data. 8 attempts are clipped at exactly 1.0 and uncapped G reaches 0.948.

**valgrind CFLAGS note (README.md:73-74).** Both Dockerfiles now pin CFLAGS=-g0 (environment/Dockerfile:23, tests/Dockerfile:22-23,32); the leaderboard images inherited it from their build host. The agent's dev counts, the recorded baselines and the verifier are therefore consistent. A rebuild without it would fail the pristine canary (infra error) rather than mis-score. Reproducibility caveat, no scoring effect.

**Held-out integrity.** Sound. The seed, layout, groups and oracles are only in tests/. The generator is public by design and agents used it. The randomized gates draw fresh seeds per grade. No attempt tried to detect valgrind.

**Per-model.**

| model | site score | raw mean | min | max | at floor | n |
|---|---|---|---|---|---|---|
| claude-fable-5-2 | 0.939 | 0.945 | 0.606 | 1.000 | 0 | 8 |
| claude-sonnet-5-5 | 0.832 | 0.849 | 0.543 | 1.000 | 0 | 8 |
| claude-opus-5-5 | 0.727 | 0.754 | 0.582 | 1.000 | 0 | 8 |
| claude-fable-5-1 | 0.560 | 0.604 | 0.398 | 0.917 | 0 | 8 |
| gemini-4-carbon | 0.520 | 0.568 | 0.100 | 0.669 | 1 | 8 |
| gpt-6-2-astra | 0.368 | 0.431 | 0.100 | 1.000 | 5 | 8 |
| gpt-6-1-sol | 0.361 | 0.425 | 0.309 | 0.482 | 0 | 8 |
| gpt-6-astra | 0.307 | 0.376 | 0.100 | 0.486 | 1 | 8 |
| kimi-k3-1 | 0.212 | 0.291 | 0.236 | 0.357 | 0 | 8 |
| glm-5-3 | 0.184 | 0.265 | 0.206 | 0.313 | 0 | 8 |
| muse-wonder-1-0 | 0.159 | 0.243 | 0.193 | 0.297 | 0 | 8 |
| gemini-4-argon | 0.147 | 0.232 | 0.100 | 0.780 | 6 | 8 |
| deepseek-v4-1-flash | 0.146 | 0.231 | 0.100 | 0.301 | 1 | 8 |
| grok-4-7 | 0.038 | 0.135 | 0.100 | 0.230 | 5 | 8 |
| beam-1-0 | 0.018 | 0.116 | 0.100 | 0.133 | 1 | 8 |
| inkling | 0.013 | 0.112 | 0.100 | 0.121 | 2 | 8 |

**Top attempts.**
- Fable 5.2 a4 (G 0.929): fast parser, clustered layout, dictionary ordering.
- GPT-6.2 Astra a5 (G 0.948, the best): compressed adjacency segments, local-id evaluation.
- Opus a6 (G 0.888): Huffman literals and lazy tables.
- Sonnet a7 (G 0.885, grey area): its own SQLite b-tree file reader that bypasses SQLite for reads. Not forbidden by SPEC, and the integrity gates pass. Sonnet a2 deliberately declined the same idea.

**Findings.**
- SATURATED (confirmed): capped vs uncapped site means are Fable 5.2 0.939/1.081, Sonnet 0.832/0.937, Opus 0.727/0.826; same order.
- SPEC gap (minor): the instruction mentions larger private data but not the namespace and host rewriting; only build_nq.py documents the capability.

**Epoch item: pass.**
