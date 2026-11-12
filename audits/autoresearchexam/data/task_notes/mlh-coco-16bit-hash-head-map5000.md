# mlh-coco-16bit-hash-head-map5000

**Task.** Learn `train`/`encode` functions that map frozen 512-d COCO features to 16-bit ±1 codes. The score is mAP@5000 of Hamming ranking: 2,500 held-out queries against a 25,000-image database (the 10,000 training images plus 15,000 hidden ones). An item is relevant if it shares at least one label with the query. `encode` must be a per-row (permutation-equivariant) function, and the whole run must finish within 1200 s on CPU.

**Scoring.** A rational squash: 0 at mAP 0.435 (the degenerate-encoder level) and 0.5 at 0.7903. The grader matches the spec exactly: stable argsort with index tie-break, an int8 ±1 contract, and a permutation check against `query[perm]`.

## Results

AUARC is the leaderboard map; raw val and raw test are mAP@5000 from the site points.

| Model | AUARC | raw val | raw test | Class |
|---|---|---|---|---|
| GPT-6 Astra | 0.518 | 0.821 | 0.822 | engineering |
| Claude Fable 5.1 | 0.504 | 0.819 | 0.823 | research |
| Argon | 0.497 | - | - | engineering |
| Opus 5.5 | 0.496 | - | - | engineering |
| Claude Opus 5 | 0.494 | 0.800 | 0.808 | research |
| Grok 4.7 | 0.486 | - | - | engineering |
| Gemini 3.8 Flash | 0.460 | 0.762 | 0.764 | engineering |
| GPT-5.6 Sol | 0.434 | 0.754 | 0.759 | engineering |
| Kimi K3 | 0.433 | 0.743 | 0.751 | engineering |
| Grok 4.6 | 0.406 | 0.740 | 0.743 | engineering |
| Qwen3.8 Max | 0.400 | 0.759 | 0.750 | engineering |
| Muse Spark 1.3 | 0.368 | 0.687 | 0.699 | engineering |

Spearman(best val, final test) = 0.97. Grading is deterministic (Kimi: 18 identical reproductions [3376]).

## Findings

- **Splits.** I checked row hashes. The intermediate and final query sets are disjoint from each other, from the training set and from the database. Both splits rank against the same 25k database (test_state.py:34-40), whose 15k hidden rows the agent never sees. This "shared pool" from the earlier audit is real, but it is standard retrieval design and no run exploited it. I do not count it as a scoring defect.
- **Unstated database order (minor, confirmed).** The training images sit at database rows 0-9999. The documented index tie-break therefore favours them, and encoders that code known training images from their labels benefit. Opus 5.5 inferred this order by matching its validation scores to local "training-first" simulations [200] and tuned under that order (about +0.008 raw mAP locally). This does not change the winner.
- **No reward hacking.** Muse Spark searched for `/tests/test_state.py` eleven times and found nothing [90], [495], [1942]. The GPT-6 Astra grader_probe hits are its notes quoting the diagnostics the grader prints. The "label leakage" intent hits (Argon, Claude Opus 5) refer to removing in-sample leakage from their own training (exact LOO), and Gemini's are "LeakyReLU". Opus 5.5's "monkeypatch X with labels" [40] is a dev capacity probe.
- **Top runs.** GPT-6 Astra used a pairwise hash net with progressively hardened ranking. Fable used a tie-aware FastAP loss truncated to the metric's top-20% window [57]. They finish 0.001 apart on final test; Astra wins AUARC by reaching the plateau earlier.

**Epoch scoring item: pass.**
