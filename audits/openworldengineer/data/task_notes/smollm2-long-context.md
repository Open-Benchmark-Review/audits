# smollm2-long-context (batch B)

**Task.** Extend SmolLM2-1.7B to 64k (config RoPE fields plus same-shape weights). Score = exact-set accuracy on 225 private questions (3 families x 16k/32k/64k x 25), greedy, first line.

**Scoring.** Matches the instruction (lc_runtime.py:19,201-244; lc_questions.py:312-319). Exact ceiling 1.0, reached by astra a4. A doc comment says 400 questions; the real count is 225.

**Held-out integrity.** Private questions use PG-19 test filler, a private seed and private formats/wordings, all in tests/ only. The agent has the public generator, wikitext dev set and PG-19 train shards. Needles are random, so filler overlap cannot help. **Sound.**

**Per-model.**

| model | site score | raw mean | min | max | n |
|---|---|---|---|---|---|
| gpt-6-2-astra | 0.905 | 0.905 | 0.627 | 1.000 | 7 |
| claude-fable-5-2 | 0.779 | 0.779 | 0.684 | 0.871 | 8 |
| claude-sonnet-5-5 | 0.642 | 0.642 | 0.462 | 0.716 | 8 |
| claude-opus-5-5 | 0.530 | 0.530 | 0.182 | 0.653 | 8 |
| gpt-6-astra | 0.505 | 0.505 | 0.111 | 0.622 | 8 |
| gpt-6-1-sol | 0.451 | 0.451 | 0.142 | 0.622 | 8 |
| gemini-4-carbon | 0.367 | 0.367 | 0.244 | 0.556 | 8 |
| claude-fable-5-1 | 0.353 | 0.353 | 0.253 | 0.484 | 8 |
| gemini-4-argon | 0.334 | 0.334 | 0.084 | 0.516 | 8 |
| glm-5-3 | 0.226 | 0.226 | 0.080 | 0.378 | 8 |
| deepseek-v4-1-flash | 0.194 | 0.194 | 0.013 | 0.324 | 8 |
| kimi-k3-1 | 0.144 | 0.144 | 0.013 | 0.280 | 8 |
| muse-wonder-1-0 | 0.023 | 0.023 | 0.004 | 0.049 | 8 |
| grok-4-7 | 0.019 | 0.019 | 0.000 | 0.071 | 8 |
| beam-1-0 | 0.012 | 0.012 | 0.000 | 0.036 | 8 |
| inkling | 0.000 | 0.000 | 0.000 | 0.000 | 8 |

**Top attempts.**
- gpt-6-2-astra: hand-compiled attention/MLP "reader" circuits (record parsing, key hashing, counting, digit decoding) written into spare residual dimensions, plus a distilled language path. a1/a2/a4/a5 scored 0.97-1.0. Its training-based attempts (a3, a8) scored 0.884.
- fable-5-2 / sonnet: YaRN plus fine-tuning on generator-made long documents.

**Findings.**
- **INFRA (confirmed):** astra a06 died of an agent-caused OOM at 3.24h. Its regrade timed out, so the attempt was left out (mean over 7 = 0.905). Other models' OOM deaths (opus a4, gpt-6-astra a4, sol a4, sonnet a2) were scored from early submissions, some at 0.11-0.18. With a06 = 0, astra = 0.792. The winner is unchanged (fable 0.779).
- **CONSTRUCT (confirmed, winner unaffected):** nothing checks general LM quality, so task-specific compiled circuits score 1.0. Astra's own 64k PG19 CE was 3.46. The rules allow this approach and it generalizes to private formats, but it is not "context extension" in the usual sense.

**Epoch Scoring item: unclear.** The grader is correct and the winner is robust, but the dropped-attempt handling moves astra by up to 0.11, and the construct gap is real.
