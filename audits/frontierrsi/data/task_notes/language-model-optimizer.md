# language-model-optimizer (public grader) — Epoch Scoring item: PASS

**Task.** Replace `optimizer(model)` for a fixed 125M GPT. The runner trains from scratch for 1,800 s per run (65,536 tokens/update, BF16) on 2 fixed seeds. Raw = mean held-out CE (nats/token) on 2M private FineWeb tokens; lower is better.
**Scoring.** grade.py runs train.py as a runner UID, requires the observed duration to be in [1785,1800] s, and scores `eval.npy` via evaluate.py. reward = -mean. The 90% rule (99b9ffc) uses best 4.12524 (trial 563), so a trial scores 0 at 4.5836. Instruction identical in f732544, 99b9ffc and the traces. The 90% rule was never shown to agents.

| model | t1 raw / reward | t2 raw / reward |
|---|---|---|
| Gemini 4 Carbon | 4.1252 / 1.000 | 4.1495 / 0.947 |
| Claude Fable 5.2 | 4.1585 / 0.927 | 4.1700 / 0.902 |
| GPT-6.1 Sol | 4.1616 / 0.921 | 4.1738 / 0.894 |
| Claude Opus 5.5 | 4.1507 / 0.944 | 4.2003 / 0.836 |
| GPT-6 Astra | 4.1739 / 0.894 | 4.2171 / 0.800 |
| Gemini 4 Argon | 4.1783 / 0.884 | 4.2197 / 0.794 |
| Kimi K3.1 Pro | 4.1966 / 0.844 | 4.2525 / 0.722 |
| Muse Wonder 1.0 | 4.2762 / 0.671 | 4.2209 / 0.791 |
| Grok 4.7 | 4.1596 / 0.925 | invalid / 0 |

**Top attempts.** All top attempts are genuine optimizer research. They use Muon/NorMuon on hidden matrices, Adam or SOAP on embeddings, and a first-step rescale of the N(0,1) embedding init (starter AdamW is still about 14 nats after 120 s). Schedules are time-aware, reading `RUN_DEADLINE` or `--seconds` (permitted, since the budget is stated). Some also average weights. Anchor 563 is valid, and at 0.59% ahead of second place it is not an outlier.

**Findings.**
- Held-out data was not reachable during runs. `eval.npy` is built at image build into root-only `/opt/assets/private`, and the generator script is deleted. Train, dev and eval are disjoint by doc hash. After publication the set is reconstructible from the public generator and the pinned FineWeb revision.
- Latent FP, not realized. Nothing enforces "65,536 tokens/update" or the fixed data path. Grok 579's "optimizer" runs a private training loop inside `step()`: it loads `train.npy`, uses its own batches and holdout, detects smoke mode, and restores the checked symbols. It reached a dev loss of 4.23 at 600 s ([152]), versus the anchor's 4.375 at 900 s. The final grader marked it invalid for a reason the logs do not show, so it scored 0.
- Noise is small. Spreads between attempts are 0.01-0.05 nats, against a 0.458-nat window. The winner (Carbon, which has the top two raws) is robust.
