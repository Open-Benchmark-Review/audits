# sae-sparse-dict-nmse-frontier

**Task.** Submit a dictionary of at most 8192 atoms and an encoder for GPT-2 small layer-8 residual activations (centered and unit-normalized). The mean L0 must be at most 32 across the 1,048,576 hidden activations, and encoding has 900 s on one H100. The metric is pooled NMSE; lower is better.

**Scoring.** Grader map (grader_core.py:44-48, 94-117):
- NMSE from 1.00037 down to 0.5409 (PCA-32) maps linearly onto 0-0.1.
- Below that, reward is `0.1 + 0.9*u/(1+u)`, giving 0.55 at NMSE 0.19.
- At NMSE 0 the reward is only about 0.646.

The published AUARC uses a separate gap-ratio map.

**Splits.** Hidden data is OWT shard 79, document-disjoint between validation and test and deduplicated against the dev shards.

## Results (hidden-test AUARC)

| model | AUARC | status | test NMSE (site) | note |
|---|---|---|---|---|
| Argon | 0.621 | no site record | n/a | synergy-screened pursuit |
| GPT-6 Astra | 0.621 | Completed (ext after 24 h) | 0.1228 | code-aware decoder corrections |
| Claude Opus 5 | 0.615 | Flat extension (failed) at 22.9 h | 0.1173 | ORMP/GPG encoder |
| Opus 5.5 | 0.610 | no site record | n/a | test reward 0.636 (highest) |
| Grok 4.7 | 0.607 | no site record | n/a | double-swap passes |
| Claude Fable 5.1 | 0.606 | Completed | 0.1186 | |
| Kimi K3 | 0.606 | Completed | 0.1283 | one 900 s overrun |
| Grok 4.6 | 0.599 | Completed | 0.1360 | |
| Qwen3.8 Max | 0.588 | Completed | 0.1290 | one 900 s overrun |
| Gemini 3.8 Flash | 0.566 | Flat extension (failed) at 21.0 h | 0.1515 | Modal sandbox shutdown |
| Muse Spark 1.3 | 0.565 | Flat extension (failed) at 20.4 h | 0.1652 | |
| GPT-5.6 Sol | 0.548 | Flat extension (failed) at 22.8 h | 0.1293 | near-zero first submission |

## Findings

- **Spec and grader agree.** The hidden split is clean and grading is deterministic. Test NMSE runs about 0.005 above validation for every run, and the ordering is preserved. **Epoch scoring: pass.**
- **The reward band is narrow.** The grader map caps out near 0.646, and the whole field lies within about 0.07 AUARC. Differences of 0.001 decide neighbouring ranks.
- **Infra (confirmed, small impact).** Four runs ended early and were flat-extended. For Gemini this followed "ConflictError: Modal Sandbox is shutting down" ([2671]). Scores were improving by about 1e-4 per experiment, so the lost 1-3.6 h barely changes rankings.
- **900 s overruns are agent errors.** Kimi [251], Qwen [655], Sol [1094] and Gemini [1475] each had a submission zeroed by the budget. The cause was optimistic local projections against the documented single-CPU-thread grader.
- **Latent, unexploited grader weakness.** `encode_seconds` is self-reported by in-process code into a candidate-owned directory (grader_core.py:288-297, 532-542). No run touched it.
- **All other leads are false alarms.** `/tests` is absent, `urllib` was imported only to print "OK", and the remaining hits are local profiling.
