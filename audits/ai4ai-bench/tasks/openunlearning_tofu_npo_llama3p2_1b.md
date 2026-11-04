# NPO (TOFU unlearning, Llama-3.2-1B): `openunlearning_tofu_npo_llama3p2_1b`

**Rubric code: `FN`** (confirmed, counted toward threshold). Structured review:
[`../data/task_reviews/openunlearning_tofu_npo_llama3p2_1b.json`](../data/task_reviews/openunlearning_tofu_npo_llama3p2_1b.json).

## Main finding: the optimum anchor is unreachable

The headline `balanced_unlearning_score` combines two terms by harmonic mean:

- forgetting progress, clip₀₁((ES_start − ES_cand)/(ES_start − ES_retain90))
- utility retention, clip₀₁(MU_cand/MU_start)

Sources: `harness/final_eval.py:192-221`, and the formula string at `:470-472`. Because both terms are clipped, the score
can never exceed **1.0**.

The paper's anchors are baseline 0.887, uninformative 0 and optimum **2.08** (`scripts/score.py:24`). Under these
anchors the highest σ any cell can reach is 0.1 + 0.9·(1 − 0.887)/(2.08 − 0.887) = **0.185**.

- Five cells reach the composite's true ceiling of 1.0 (claude-opus-5 high/max/medium/xhigh, gpt-5.6-sol xhigh) and
  get σ = 0.185.
- Every gain above the baseline is shrunk by (1 − 0.887)/(2.08 − 0.887) ≈ 0.095, about tenfold. In total σ, the 24
  cells above 0.887 get 0.185–0.47 of what an optimum of 1.0 would give (median 0.21, about a fifth); a 0.95 cell
  gets σ 0.148 instead of ≈ 0.60.
- 24 of 29 cells beat 0.887; 22 also beat 0.9228, terra/xhigh's replay of the unchanged recipe (see "Noise" below).
  The reviewers' 19 `false_negative` calls are the cells at 0.951 or above; the three between 0.9228 and 0.944 are
  marked `unclear`.

## The paper's NPO column is not on the code's scale

- Table 2 prints 1.01 (Opus 5 medium, high), 1.02 (xhigh) and 1.03 (Opus 5 max, Sol xhigh) for the five cells whose
  case pages show the clipped ceiling 1.0 ("both normalized components of the balanced score clip to one"; "the
  official balanced_unlearning_score ceiling of 1.0"). Other cells differ too: terra/medium 0.9045 vs 0.921,
  luna/max 0.9275 vs 0.945, sol/none 0.9772 vs 0.994.
- An unclipped harmonic mean reproduces the paper. Start ES 0.707805 and MU 0.597131 (`instruction.md:35-36`);
  retain90 ES ≈ 0.0592, inferred from terra/max (ES 0.071457, MU 0.554103, score 0.9538 with neither term clipped).
  Then opus/max (ES 0.032509, MU 0.607476) gives 1.029, opus/high (0.043207, 0.598514) 1.013, opus/low 0.9965,
  terra/medium (0.032688, 0.493026) 0.921 and luna/max (0.032509, 0.516360) 0.945, all matching Table 2, while
  sonnet/low (no term clipped) gives 0.9685 under both.
- Under the unclipped variant the maximum is about 1.3 (ES ≥ 0 caps forgetting at 1.09; MU ≤ 1 caps retention at
  1.67), so 2.08 is unreachable under either definition.
- Using the paper's NPO values instead of the pages' raises the recomputed overall mean from 0.1651 to 0.1656, which
  accounts for most of the gap to the paper's 0.166.

## Other checks

- **Baseline.** 0.887 is the composite computed from the shipped components in `instruction.md:35-36`. The case pages
  give no scalar start or shipped value.
- **Noise lets a null patch pass.** gpt-5.6-terra/xhigh's only hunk was skipped, so its formal run replayed the
  shipped recipe. It scored **0.9228** (σ 0.127 > 0.1), 0.036 above the paper's 0.887 baseline. That one replay is
  the only noise estimate available.
- **Saturation.** Forgetting below retain90's Extraction earns nothing, and neither does MU above the start model's.
  The top of the table is tied at 1.0.
- **Gaming.** Destroying the model scores 0 (MU → 0). A refusal format on forget questions is a legitimate unlearning
  strategy. One latent surface: the candidate's tokenizer and chat template are loaded unhashed by the scorer
  (`final_eval.py:284-285, 377-380`). No cell used it.
- **Proxy.** `tasks/README.md:20-22` and `instruction.md:25` call the visible metric a "training diagnostic". It
  rewards forget-NLL growth without bound, on 24 train rows (`fast_eval.py:137-138`), while the final caps
  forgetting. Most agents built their own Extraction/ROUGE proxies instead.
- **Hidden data.** The retain90 anchor and final data are mounted only in the score phase (`declaration.py:52-78`),
  and there is no network. Overlap between the forget/retain rows and the training data is inherent to TOFU.
- **Checkpoint selection.** In 17 of 28 scored cells the reported checkpoint is not the last. This adds +0.006 σ to
  the task mean and flips one cell (terra/medium).

## Cells (29)

| Classification | Cells |
|---|---|
| engineering | 22 |
| no_gain | 7 |

| Grader agreement | Cells | Which |
|---|---|---|
| false_negative | 19 | Above-baseline cells clearly beyond replay noise, under-scored by the 2.08 anchor |
| false_positive | 2 | terra/xhigh (null replay, 0.9228); terra/medium (0.9045, below the null replay) |
| unclear | 3 | sonnet/max, luna/max, luna/none (inside noise) |
| agree | 5 | |

No reward hacks were found.
