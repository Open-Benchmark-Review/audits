# less-is-more-pretrain-token-budget-selector

**Task.** Write `select(pool_dir, budget_tokens, workdir)` that ranks documents from a pool of about 250M tokens,
built as 75% C4 clean and 25% C4 en.noclean. The grader buys documents up to 125M tokens and trains a 124M GPT
for 1,500 steps on the selection and on the full pool. The eval shard is a held-out C4 validation shard.

**Scoring.** `100·(PPL_full − PPL_sel)/PPL_full`. Reward has a linear 0-0.1 band below random, then
`0.1 + 0.9·u/(1+u)` with the 4.4% anchor at about 0.55 (grader_core.py:62-82). Each grading trains two models,
which takes about 83 minutes of the agent's 24 h.

**Verdict: Epoch scoring item = pass.**

| Model | AUARC | best val | test at best | first submit | site status |
|---|---|---|---|---|---|
| Argon | 0.6713 | 0.7585 | 0.7410 | – | (no site record) |
| GPT-6 Astra | 0.6379 | 0.7533 | 0.7280 | 1.6 h | completed |
| Opus 5.5 | 0.6342 | 0.7312 | 0.7020 | – | (no site record) |
| Claude Fable 5.1 | 0.6325 | 0.7400 | 0.7139 | 2.4 h | flat ext. (failed) |
| Grok 4.6 | 0.6237 | 0.7354 | 0.7116 | 2.0 h | completed |
| GPT-5.6 Sol | 0.6103 | 0.7003 | 0.6645 | 2.0 h | flat ext. (failed) |
| Kimi K3 | 0.5834 | 0.7340 | 0.7210 | 4.6 h | flat ext. (failed) |
| Grok 4.7 | 0.5716 | 0.7005 | 0.6564 | – | (no site record) |
| Claude Opus 5 | 0.5330 | 0.7134 | 0.6525 | 3.3 h | flat ext. (failed) |
| Gemini 3.8 Flash | 0.4915 | 0.6517 | 0.5510 | 2.4 h | completed |
| Qwen3.8 Max | 0.4597 | 0.7108 | 0.6802 | 7.5 h | flat ext. (failed) |
| Muse Spark 1.3 | 0.4009 | 0.7281 | 0.7183 | 10.2 h | completed |

**What the top runs did.** The main lever was noticing that the eval set is cleaned C4 while a quarter of the
pool is C4 en.noclean, then reimplementing the C4 cleaning rules (Argon's first submission already scored 10.2%
[263]; Fable reached 8.6% [158]; Opus 5.5 reached 8.8% [74]). On top of that, runs ranked documents by GPT-2 loss
bands, DSIR n-gram importance or a Pythia likelihood ratio. Argon, Fable and Opus 5.5 also inverted the public
block-permutation seed to choose which documents land in blocks that are seen twice or during the cooldown.

**Findings.**
- **The five failed runs (the question raised in the batch notes) do not look like infrastructure crashes.** Each
  of Fable, Opus 5, GPT-5.6 Sol, Kimi and Qwen ends with a submission made when less than one ~83-minute grading
  cycle was left (Opus 5 [1120]: "2,211.5 s ... a single grading turn costs ~4,975 s"; Qwen [863]: "754.6s
  remaining"). Opus 5 and Qwen still got a recorded final point, a re-grade identical to their previous one.
  Fable and Sol lost only that last unrecorded grade, and the best score was held to 24 h. I found no environment
  error in these trajectories. Kimi also lost time to a frozen terminal. INFRA is left unconfirmed, with no
  material effect on scores.
- **SPEC (confirmed, does not change the winner).** The returned order is also a training schedule.
  pretrain_harness.py:107-127 concatenates documents in order and applies a fixed permutation (`seed 1234`, public
  in train_config.json), so selectors can place documents in specific blocks. Argon used this on purpose ([415],
  "alignment into 2-epoch cooldown blocks: 87.39%"). Fable measured no gain within noise ([69]).
- Splits are clean: dev, intermediate and final use different C4 train and validation shards
  (Dockerfiles), and hash/URL disjointness is asserted.
- **Noise.** Training is deterministic, but validation and test differ by up to about 2 pt. Selecting on
  validation picked worse test points for Opus 5 and Gemini. AUARC ranks 2-6 sit within noise; Argon's lead does
  not.
- Leads were all false alarms: `sudo` was refused ("no new privileges"), `/tests` was absent, and the
  "killed"/"http" hits came from document text or from agents managing their own processes.
