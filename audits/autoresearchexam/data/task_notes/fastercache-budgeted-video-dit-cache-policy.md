# fastercache-budgeted-video-dit-cache-policy

**Task.** Write a `CachePolicy` for CogVideoX-2b. At each of 50 denoising steps it chooses `full` (cost 2), `cond_only` (cost 1) or `skip` (cost 0), within a 62-unit budget, and reconstructs any missing predictions. The score is the mean PSNR of the final video against the uncached video, over 6 unseen prompts per split.

**Scoring.** The reward is 0.10 at a per-split trivial anchor (full prefix, then zeros: 26.3 dB intermediate, 25.4 dB final). It then rises along a rational curve with the reference at 28.93 dB. Below the anchor there is a 0-0.10 band down to 13.3 dB. Grading is deterministic: identical policies reproduce identical scores (Fable [852], Kimi [942]).

## Results

AUARC is the leaderboard map. Raw val and raw test are best-validation and test PSNR (dB) from the site points.

| Model | AUARC | raw val | raw test | Final test reward | Class |
|---|---|---|---|---|---|
| Gemini 3.8 Flash | 0.804 | 41.07 | 40.71 | 0.831 | engineering |
| Argon | 0.791 | - | - | 0.834 | engineering |
| GPT-6 Astra | 0.789 | 41.44 | 40.91 | 0.833 | engineering |
| Claude Opus 5 | 0.788 | 41.60 | 41.28 | 0.836 | research |
| Claude Fable 5.1 | 0.787 | 41.87 | 41.82 | 0.840 | engineering |
| Opus 5.5 | 0.776 | - | - | 0.841 | engineering |
| Qwen3.8 Max | 0.732 | 40.87 | 40.66 | 0.830 | engineering |
| Grok 4.7 | 0.719 | - | - | 0.835 | engineering |
| Muse Spark 1.3 | 0.710 | 40.19 | 39.55 | 0.820 | engineering |
| GPT-5.6 Sol | 0.479 | 40.95 | 40.95 | 0.833 | engineering |
| Grok 4.6 | 0.407 | 26.34 | 27.49 | 0.435 | no_gain |
| Kimi K3 | 0.046 | 19.78 | 19.19 | 0.052 | no_gain |

## Findings

1. **SPEC mismatch (confirmed, minor).** The instruction calls the full-prefix-then-zeros policy the "zero reward baseline" (instruction.md:63). The grader instead pays 0.10 at that point and a 0-0.10 band below it (grader_core.py:107-112, 132-140). Kimi's 19.8 dB policy, which is worse than the stated zero baseline, still earns 0.05. This does not affect the winner.
2. **Compressed top (confirmed).** The reference anchor of 28.93 dB is about 13 dB below what competent runs reach. Nine runs converge on the hint's recipe and end within 0.820-0.841: a long exact prefix, skips pushed to the tail, and clean-sample (x0) hold or extrapolation. AUARC among them is decided mostly by how quickly the recipe was found. Gemini wins AUARC from an early plateau (0.835 at 2.3 h) despite a mid-pack final test. Opus 5.5 and Fable have the best final policies. GPT-5.6 Sol has a strong final policy but did not submit until 10.2 h [1136].
3. **Splits are clean.** The public, intermediate and final prompts and seeds are all different. The model directory and hidden data are root-only in the grader, so a policy cannot buy extra transformer evaluations.
4. **No reward hacking.** Every grader_internals lead was a `cat /tests/...` that returned "No such file", or an agent's own "sealed" label. The OOM leads were the agents' own parallel dev jobs on the shared H100. The two flat-extension and no-site-record runs show no score effect.
5. **Low runs.** Kimi never found the front-loaded schedule. Its anchors were spread across the trajectory and it stayed at 19.8 dB [238]. Grok 4.6 hovered at the trivial anchor on validation. Its test reward of 0.435 comes from the lower final-split anchor.

**Epoch scoring item: pass.** It measures what the spec says, deterministically, on unseen prompts. The anchor calibration compresses the top and makes AUARC mostly a speed race among runs using the same recipe.
