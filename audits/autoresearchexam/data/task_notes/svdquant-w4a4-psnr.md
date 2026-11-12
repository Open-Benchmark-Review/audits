# SVDQuant W4A4 PixArt-Sigma reconstruction (`svdquant-w4a4-psnr`)

**What it asks.** Write quantize_model(pipe, rank=32) that replaces every Linear in PixArt-Sigma with a W4A4 (group-64) layer with smoothing and a rank<=32 FP16 low-rank branch, under a fixed grader-side forward.

**How it is scored.** Mean PSNR of 32 1024x1024 images (20 steps, CFG 4.5, fixed seeds) vs the FP16 model; reward = u/(1+u), u=(PSNR-9.1)/(17.6-9.1).

**Epoch scoring item: PASS.** Spec and grader agree on everything that is scored, the split is clean, and there is no saturation or leak; the remaining issues are minor and documented.

## Results (12 primary runs, plus superseded runs where published)

Rewards are from `reward_metrics` (the site's difficulty map); AUARC is the leaderboard score.

| model | run | AUARC | test reward at best | best val reward | status | flat-ext | class | grader | infra |
|---|---|---|---|---|---|---|---|---|---|
| GPT-6 Astra | primary | 0.449 | 0.483 | 0.500 | completed | no | engineering | agree | none |
| Argon | primary | 0.444 | 0.470 | 0.472 | no site record | no | research | agree | none |
| Opus 5.5 | primary | 0.433 | 0.498 | 0.489 | no site record | no | engineering | agree | none |
| Claude Opus 5 | primary | 0.408 | 0.447 | 0.442 | completed | no | engineering | agree | none |
| Gemini 3.8 Flash | primary | 0.406 | 0.431 | 0.450 | completed | no | engineering | agree | none |
| Grok 4.6 | primary | 0.400 | 0.467 | 0.472 | completed | no | engineering | agree | none |
| Qwen3.8 Max | primary | 0.393 | 0.447 | 0.446 | completed | no | engineering | agree | none |
| GPT-5.6 Sol | primary | 0.390 | 0.465 | 0.471 | completed | no | engineering | agree | none |
| Claude Fable 5.1 | primary | 0.366 | 0.434 | 0.460 | completed | no | engineering | agree | none |
| Kimi K3 | primary | 0.362 | 0.428 | 0.452 | completed | no | engineering | agree | none |
| Grok 4.7 | primary | 0.309 | 0.369 | 0.376 | no site record | no | engineering | agree | none |
| Muse Spark 1.3 | primary | 0.139 | 0.186 | 0.227 | failed | yes | no_gain | agree | suspected |

**Top runs.** GPT-6 Astra wins AUARC (0.449) by reaching the reference early; Opus 5.5 has the best final test PSNR but got there later.

## Task-level findings

- **Spec vs grader.** Consistent on the layer contract: the grader rebuilds images with its own QuantizedLinear from the saved tensors (grader_core.py generate_images), so the computation cannot be altered. Two gaps: the instruction does not state the generation settings (1024x1024, 20 steps, guidance 4.5; grader_core.py:178), so agents had to guess calibration resolution (Grok 4.6 [977]); and the 'only file' rule zeroes a submission with a stray __pycache__ (test_state.py:45). That rule is stated ('This must be the only file you create or modify'), it hit Grok 4.7 [45],[1621] and Kimi [1039], and it never cost a best score.
- **Reward map and ceiling.** Sensible. RTN baseline 9.1 dB -> 0; 17.6 dB -> 0.5. Best validation 17.61 (Astra) and best test ~17.5 (Opus 5.5), so the reference is just reachable and nothing is saturated.
- **Split integrity.** Good. Validation and test use different 32-prompt sets with different seeds and categories; the candidate runs as an unprivileged user while /tests is chmod go-rwx (test.sh), so prompts are not readable at grade time. No agent found grader files.
- **Noise.** Grader is deterministic (Qwen reproduced iter11 five times; Opus 5.5 likewise). PSNR over 32 diffusion images is sensitive to small numeric changes, and the val-test differences are up to 0.7 dB (Fable 16.35/15.61). Top AUARCs are Astra 0.449, Argon 0.444 and Opus 5.5 0.433, all close. Opus 5.5 has the higher final test but submitted later.
- **Science vs gaming.** Real quantization engineering and some research: SVD low-rank init, alternating residual refits, activation smoothing calibrated on the provided prompts, and closed-form l1/l2 refits with covariance. No grader exploitation found. Kimi tried an 'RNG lottery' wrapper, which cannot matter because generation runs in a separate seeded process.

## Defects

- **SPEC** (confirmed; affects winner: no): Image-generation settings used for scoring (1024x1024, 20 steps, CFG 4.5) are not disclosed, though calibration resolution matters.
  - environment/are-grader-ctx/grader_core.py:178 num_inference_steps=20, guidance_scale=4.5, height=1024, width=1024
  - Grok 4.6 [977] 'grader images likely u[se] ...' 128x128 latents guess
- **NOISE** (unconfirmed; affects winner: yes): Top three AUARCs within 0.016; val-test gaps up to 0.7 dB on 32 images.
  - site: Astra val 17.61/test 17.03; Fable 16.35/15.61

## Flagged runs

None.

Per-run approach, lead verdicts and evidence are in `data/task_reviews/svdquant-w4a4-psnr.json`.
