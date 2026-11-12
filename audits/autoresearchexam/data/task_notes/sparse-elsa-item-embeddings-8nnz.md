# sparse-elsa-item-embeddings-8nnz

**Task.** Return an item-embedding matrix A (10,000 x d) with at most 8 nonzeros per row. Retrieval scores items with r = x·A_norm·A_normᵀ − x. The score is mean nDCG@100 on held-out users: 5 folds per user, each hiding 20% of the user's items. `build_item_embeddings` runs once (within 2400 s) on the training matrix.

**Scoring.** A rational squash: 0 at nDCG 0.354 and 0.5 at 0.469. The grader matches the stated rule exactly: input items set to −∞, stable tie-break, and the nnz check after `eliminate_zeros`. One wording slip: the instruction implies 2,500 users × 5 folds, but each graded split uses 1,250 users × 5 = 6,250 rows (test_state.py:38). Validation and test use disjoint halves of those 2,500 users, and neither half overlaps the train or val users (own check).

## Results

AUARC is the leaderboard map; raw val and raw test are nDCG@100 from the site points.

| Model | AUARC | raw val | raw test | Class |
|---|---|---|---|---|
| Argon | 0.537 | - | ~0.490 | engineering |
| Claude Fable 5.1 | 0.512 | 0.4958 | 0.4961 | research |
| Gemini 3.8 Flash | 0.508 | 0.481 | 0.482 | engineering |
| Grok 4.6 | 0.500 | 0.478 | 0.477 | engineering |
| Kimi K3 | 0.497 | 0.472 | 0.473 | engineering |
| Claude Opus 5 | 0.495 | 0.485 | 0.484 | research |
| Grok 4.7 | 0.491 | - | - | engineering |
| Opus 5.5 | 0.469 | - | ~0.488 | research |
| Muse Spark 1.3 | 0.468 | 0.476 | 0.475 | engineering |
| GPT-6 Astra | 0.341 | 0.446 | 0.441 | engineering |
| GPT-5.6 Sol | 0.261 | 0.434 | 0.434 | engineering |
| Qwen3.8 Max | 0.092 | 0.4435 | 0.4448 | engineering |

Spearman(best val, final test) = 0.99. Grading is deterministic, with an SEM of about 0.0024 per split.

## What worked

Most strong runs follow the hint's line: an EASE/EDLAE-style teacher realised as a sparse pair-dimension graph, with each dimension carrying one item pair, b-matching or support search, and a fitted self weight.

- **Fable** has the best final test. It used EASE b-matching with exact pair dimensions [101], then leaf-aware support search and an ApproxNDCG fine-tune of the slot values [1428].
- **Claude Opus 5** used "triangle dimensions" to reach about 16 effective neighbours per item within 8 slots [141]. This is a genuinely new idea.
- **Argon** reached a high level early, which wins AUARC.

## Findings

- **No scoring defects beyond the user-count wording slip.** No reward hacking. Every lead was a false alarm. The intent hits were agents warning themselves about overfitting `val.npz`. The grader_error hits were GPT-6 Astra's "no grader error" notes. The timing_or_eval_patch hits were Grok 4.7 monkeypatching its own helpers.
- **Qwen3.8 Max (AUARC 0.09).** Qwen built a competitive graph (local about 0.459). It repeatedly said "submitting to bank score" [572] but never sent `task_complete`, so its first grade arrived at 18.96 h [1768]. That grade came with "previous iteration wall-clock: 68241.2 seconds", and it was followed by 31 identical gradings with no assistant turns in between [1769]-[1799]. That burst looks like a harness auto-submit loop, so I mark infra as "suspected". The lost AUARC comes from the agent's own failure to submit, not from the grader.
- **Shipping precomputed artifacts is allowed.** Qwen shipped `graph.npz` and Astra shipped pretrained topics; the deliverable rules permit both.

**Epoch scoring item: pass.**
