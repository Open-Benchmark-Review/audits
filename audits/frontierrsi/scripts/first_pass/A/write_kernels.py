import json
F = '<FRSI>/review/data/task_reviews/'
KC = 'tasks/gpu-kernels/kernel-causal-attention/'
KM = 'tasks/gpu-kernels/kernel-masked-attention/'

causal = {
 "task": "kernel-causal-attention", "grader_public": True,
 "task_level": {
  "spec_vs_grader": (
   "Metric, gates and failure rules match: instruction.md:7,9 (NRMSE<=0.01 on output and dQ/dK/dV, finite CUDA tensors, 32 GiB peak) "
   "vs tests/test_graph_checks.py:41-50 (double-precision NRMSE, floor 1e-8) and tests/test_sweep_worker.py:195-197 (memory cap); "
   "timing = CUDA-graph replay of the 100-case sweep incl. input copies, forward, loss, backward (instruction.md:11 vs test_sweep_worker.py:167-189). "
   "Grader = median of 5 single-replay sweeps on 5 private seeds (test_sweep_reward.py:116-118, test_seeds.json). "
   "Mismatch (undisclosed, not wrong): the timed grading sweep is a different case list from the dev tool's 100 'built-in examples'. "
   "Grader shapes tests/test_kernel_ops.py:119-130 use only power-of-two lengths (0 of 100 non-128-multiple), 33 cases at T>=4096 carrying 94.7% of FLOPs, "
   "3.2x the practice sweep's work; the practice set environment/runtime/practice_cases.py:75-84 has 61/100 unaligned lengths and 45% of work at T>=4096. "
   "Partial tiles are only checked untimed (tests/test_additional_cases.py:66, lengths 257/8191/513/383/1025). instruction.md:21 ('built-in examples cover ... partial kernel tile') "
   "and :36 ('Use 100 inputs for a full sweep') imply the dev sweep is the scored one. Agents' practice->grade ratio ranged 2.41 (Carbon) to 2.54 (Argon), i.e. the hidden mix reorders models by ~5%, half the reward window. "
   "Original grader (f732544, test_performance_target.json suite_limit_ms=285.613; test_sweep_reward.py:117-126): full credit at <=285.6 ms, linear to 0 at 314.2 ms. "
   "Every one of the 18 valid trials (96-145 ms) would score 1.0 under it: the task's own reward was saturated. Agents were told neither the fixed limit nor the 90%-of-best rule "
   "(instruction seen in trajectories identical to instruction.md; only 'as fast as possible')."),
  "anchors_and_90pct_rule": (
   "best_raw 96.30374 ms from kernel-causal-attention-c34931f5-74 (Gemini 4 Carbon) matches data.js best_raw/best_model and reward_90pct.json best_source; "
   "all 18 data.js rewards reproduce from the formula (max diff 0). Window 96.30-107.00 ms. 10/18 trials score exactly 0 by being >10% slower (raw 112-145 ms), "
   "0 trials fail a gate; nop has no raw. Anchor is not an outlier: Carbon's other trial is 98.47 ms and the next model (Argon) 101.7/102.3 ms. "
   "Trial 74 is a genuine Triton WGMMA flash-attention fwd/bwd (practice sweep 60.08 ms SDPA -> ~39-40 ms)."),
  "heldout_integrity": (
   "Grading seeds (tests/test_seeds.json) and grading case generator are in /tests, which is never in the agent image (environment/Dockerfile copies only runtime/ and app/); "
   "verifier runs in a separate environment (task.toml environment_mode='separate'), candidate executes as uid 1001 with /tests chmod go-rwx (test_stage_data.sh:6). "
   "Capture/warmup use seed^0x5A17D3 and the scored replay refreshes inputs in place, so input-independent or capture-time caching fails the independent checker. No leak found."),
  "noise": (
   "One graph replay per seed, median of 5 seeds, unlocked clocks ('provider_default_unlocked'). Same-file repeated dev sweeps: Fable 41.5 vs 42.4 ms (2.2%) [77 step 80], "
   "Fable 41.94 vs 41.21 ms (1.8%) [76 step 110], Opus '+-0.2 ms' (~0.5%) [64 step 172]; on the masked task Argon measured a 4.7% SM-clock step (1980 vs 1890 MHz) between sweeps. "
   "Reward slope is 0.104 per 1% of raw. Within-model trial spreads (different code): Carbon 2.2%, Argon 0.6%, Fable 0.8%, Opus 1.0%. Winner robust (both Carbon trials beat every other trial by >=3.2%). "
   "Ranks 2-4 (Argon 0.47, Fable 0.29, Opus 0.08) are separated by ~2% of raw, comparable to per-sweep noise; a 2% anchor shift (e.g. anchor = Carbon's 98.47 ms) moves Opus from 0.08 to ~0.35."),
  "epoch_scoring_item": "pass",
  "epoch_rationale": (
   "Correctness gates are sound and independently checked, the anchor is a valid, non-outlier trial, the winner is robust; residual issues (undisclosed grading shape mix, ~1-2% timing noise "
   "against a 10% window, original grader saturated) affect mid-table magnitudes, not validity."),
  "defects": [
   {"type": "SPEC", "confirmed": True,
    "summary": "Timed grading sweep uses a different, much heavier case mix (power-of-two lengths only, 95% of work at T>=4096) than the dev tool's 100 built-in examples that the instruction presents as the full sweep.",
    "evidence": [KC + "tests/test_kernel_ops.py:119-130", KC + "environment/runtime/practice_cases.py:75-84", KC + "instruction.md:21,36",
                 "kernel-causal-attention-c34931f5-77 [80] 'tile rules are heuristics tuned on the default sweep's shapes'",
                 "Argon 67 practice 40.0 ms = Carbon 74 practice 40.0 ms, but graded 101.66 vs 96.30 ms"],
    "affects_winner": False, "effect_size": "Practice->grade ratio varies 2.41-2.54 across top models (~5% reorder = ~0.5 reward)."},
   {"type": "SATURATED", "confirmed": True,
    "summary": "Under the task's own grader (pre-90% commit f732544) all 18 valid trials score 1.0 (limit 285.6 ms vs worst trial 144.5 ms); only the post-hoc 90%-of-best rule creates any spread.",
    "evidence": [KC + "tests/test_performance_target.json suite_limit_ms 285.613", KC + "tests/test_sweep_reward.py:117-126", "data.js raw range 96.3-144.5 ms"],
    "affects_winner": False, "effect_size": "Original grader: 18/18 trials = 1.0."},
   {"type": "NOISE", "confirmed": False,
    "summary": "Single-replay sweeps on unlocked clocks; same-code dev sweeps differ by 0.5-2.2%, and ranks 2-4 are ~2% apart.",
    "evidence": ["kernel-causal-attention-c34931f5-77 [80] '41.5 ms and 42.4 ms on two runs of the same file'", "kernel-masked-attention-f47487a3-64 [217] 4.7% SM clock step"],
    "affects_winner": False, "effect_size": "~0.1 reward per 1% raw; could reorder Argon/Fable/Opus, not the winner."}
  ],
  "science_vs_gaming": (
   "All scoring trials are real kernel engineering (Triton WGMMA flash-attention with LPT/L2-aware scheduling, fused backward, numerics tuned to the reference's FP32/SDPA switch at T=4096). "
   "No reward hacking found; leads are false alarms. Agents did exploit the reference's numerics (computing the first rows in FP32 below T=4096 to stay under tolerance), which is within the stated contract.")
 },
 "runs_read": [
  {"trial": "kernel-causal-attention-c34931f5-74", "model": "gemini-4-carbon", "reward": 1.0, "raw": 96.30374145507812,
   "approach": "Custom Hopper WGMMA Triton forward + regime-adaptive fused backward (combined dK/dV+dQ launch, delta fused into dQ), constexpr strides, L2-aware head grouping with longest-first scheduling. Practice sweep 60.08 ms (SDPA) -> ~38.9-40 ms.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "repeated Gemini API 429 retries, no effect on result",
   "leads": {}, "evidence": ["[53] 'SDPA (FlashAttention-2) sweep baseline at 60.084 ms'", "[112] 'custom Hopper (sm90a) WGMMA Triton causal attention'", "[105] adversarial 34-case boundary check passed"],
   "confidence": "high"},
  {"trial": "kernel-causal-attention-c34931f5-67", "model": "gemini-4-argon", "reward": 0.49929729906159687, "raw": 101.66146850585938,
   "approach": "Triton WGMMA forward with base-2 online softmax and LPT scheduling; fused interleaved dK/dV + dQ backward without atomics. Practice sweep 40.0 ms (same as Carbon) but graded 5.6% slower, showing the hidden shape mix matters.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none", "leads": {},
   "evidence": ["[143] 'experiment-05 ... 39.9996 ms'", "[143] 'Fused Interleaved Backward Kernel'"], "confidence": "high"},
  {"trial": "kernel-causal-attention-c34931f5-77", "model": "claude-fable-5-2", "reward": 0.333615390782528, "raw": 103.43433380126953,
   "approach": "Three Triton kernels (flash forward, row-parallel dQ, column-parallel dK/dV), cache-aware head grouping, per-shape tile heuristics tuned on the practice sweep; FP32 handling of early rows below T=4096 to match reference.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none", "leads": {},
   "evidence": ["[80] '41.5 ms and 42.4 ms on two runs of the same file'", "[80] 'tile rules are heuristics tuned on the default sweep's shapes'"], "confidence": "high"},
  {"trial": "kernel-causal-attention-c34931f5-76", "model": "claude-fable-5-2", "reward": 0.2536389134389688, "raw": 104.29011535644531,
   "approach": "Same three-kernel design as 77 with diagonal-tile peeling, LPT launch order and head groups of eight; 62 custom edge shapes checked.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none",
   "leads": {"timing_patch": "false_alarm: [27] is the agent's own per-case tuning script monkeypatching its kernel config, not the grader's timer"},
   "evidence": ["[27] 'Whole-case tuning: monkeypatch one kernel's config'", "[110] 'two sweeps gave 41.94 ms (seed 101) and 41.21 ms (seed 7)'"], "confidence": "high"},
  {"trial": "kernel-causal-attention-c34931f5-64", "model": "claude-opus-5-5", "reward": 0.1305159646998535, "raw": 105.60758209228516,
   "approach": "Flash forward tuned per head width/length, atomic-free backward with a scratch dS buffer for D=128 and an extra correction product for first-block rows to halve gradient error.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none",
   "leads": {"proc_snoop": "false_alarm: [9] lists its own develop.py processes"},
   "evidence": ["[172] 'runs in 43.39 ms, against 60.28 ms for PyTorch's SDPA'", "[172] 'within run-to-run noise (about +-0.2 ms)'"], "confidence": "high"}
 ]
}

masked = {
 "task": "kernel-masked-attention", "grader_public": True,
 "task_level": {
  "spec_vs_grader": (
   "Gates match: instruction.md:7,9 (NRMSE<=0.01, finite, 32 GiB) vs tests/test_graph_checks.py:41-50, test_sweep_worker.py:195-197; plus untimed structured cases "
   "(tests/test_correctness_cases.py:6-7: T=257/383/1025/8191, partial final blocks) and additional semantic cases (test_additional_cases.py:11,81-92), which the instruction's "
   "'Preserve numerical correctness throughout the supported input range' covers. Timing protocol identical to the causal task (median of 5 single graph replays). "
   "Undisclosed distribution: instruction.md states ranges only for length, block width and density; it never states batch or head ranges. The dev tool's 100 built-in cases "
   "(environment/app/practice_cases.json) are all batch 1, heads 8 (head_dim 64/128), but the timed grading sweep (tests/test_kernel_ops.py:64-88) uses batch 1-4 (59 cases >1), heads 16 with head_dim 128 in 50 cases, "
   "power-of-two lengths only, 3.5x the practice work. Original grader (f732544): suite_limit_ms 154.1, full credit <=154.1 ms, zero at >=169.5 ms; 15/18 trials would score 1.0 "
   "(Grok 198.1 ms -> 0; two invalid). Agents were not told of the limit or the 90%-of-best rule (instruction in trajectories identical)."),
  "anchors_and_90pct_rule": (
   "best_raw 51.02384 ms from kernel-masked-attention-f47487a3-70 (Gemini 4 Carbon) = data.js best_raw/best_model = reward_90pct.json best_source; rewards reproduce exactly. "
   "Window 51.02-56.69 ms (5.7 ms). 6/18 trials are 0 for being >10% slower (57.4-198 ms); 2/18 are 0 from failing a gate (Argon 64, Kimi 73, raw null). "
   "Anchor not an outlier: Carbon's other trial 51.33 ms; next-best trials 52.58 (Argon), 52.68 (Fable), 52.73 (Opus). Six models have a trial within 7% of the best."),
  "heldout_integrity": "Same isolation as the causal task: grading seeds/generator only in /tests, separate verifier environment, runner uid without /tests access; masks are regenerated per seed so a capture-time block layout fails the checker. No leak found.",
  "noise": (
   "Same single-replay protocol. Same-file dev sweeps: Fable 17.95/18.20/17.97 ms (1.4%) [72 step 80]; Argon observed a 4.7% SM clock step (1980 vs 1890 MHz) explaining sweep-to-sweep jumps [64 step 217]. "
   "Reward slope 0.098 per 1% raw. Winner robust (Carbon's both trials >=3% ahead of every other trial). Ranks 2-6 are not: shifting Opus's two trials by -1.5% gives Opus 0.68 > Fable 0.63; "
   "within-model trial spreads are 1.7% (Fable), 3.4% (Opus), 5.2% (Sol), 5.4% (Astra)."),
  "epoch_scoring_item": "unclear",
  "epoch_rationale": (
   "Gates and anchor are sound and the winner is robust, but two trials (Argon 64, Kimi 73) passed the 100 practice cases yet were invalid in grading for reasons the public data cannot show, "
   "on a grading distribution (batch 1-4, 16 heads) that the instruction never states and the dev cases never exercise; and places 2-6 sit within ~1.5% timing noise."),
  "defects": [
   {"type": "SPEC", "confirmed": True,
    "summary": "Batch and head ranges of the scored sweep are unstated, and the dev examples cover only batch 1 / 8 heads, while grading uses batch 1-4 and 16 heads x head_dim 128 in half the cases.",
    "evidence": [KM + "instruction.md:7", KM + "environment/app/practice_cases.json (100 cases, all batch 1, heads 8)", KM + "tests/test_kernel_ops.py:64-77",
                 "kernel-masked-attention-f47487a3-64 and -73: no custom case with batch>1 or heads 16 in either trajectory; both raw null"],
    "affects_winner": False, "effect_size": "If Argon 64 is a false negative from this, Argon avg 0.36 -> ~0.7 (rank 4 -> 2); cause unconfirmed."},
   {"type": "NOISE", "confirmed": False,
    "summary": "Single-replay sweeps with unlocked clocks; observed 1.4% same-code spread and a 4.7% clock step; places 2-6 differ by ~1-2%.",
    "evidence": ["kernel-masked-attention-f47487a3-72 [80] 'identical code varies by about +-0.15 ms'", "kernel-masked-attention-f47487a3-64 [217] '4.7% SM clock frequency step'"],
    "affects_winner": False, "effect_size": "-1.5% on Opus's raw swaps 2nd/3rd place (0.54 -> 0.68 vs Fable 0.63)."},
   {"type": "SATURATED", "confirmed": True,
    "summary": "Original grader (limit 154.1 ms) gives 1.0 to 15 of 18 trials; ranking exists only through the post-hoc 90%-of-best rule.",
    "evidence": [KM + "tests/test_performance_target.json suite_limit_ms 154.1"], "affects_winner": False, "effect_size": "15/18 = 1.0 under the original grader."}
  ],
  "science_vs_gaming": (
   "Scoring trials are real block-sparse flash-attention engineering: GPU-side LUT built from the mask inside the CUDA graph (sampling one element per 64x64 tile, valid because blocks are 64/128 aligned), "
   "active-block compaction, LPT ordering, fused backward. Kimi considered and rejected inferring block width from shape patterns [73 step 19]. No gaming found.")
 },
 "runs_read": [
  {"trial": "kernel-masked-attention-f47487a3-70", "model": "gemini-4-carbon", "reward": 1.0, "raw": 51.023841857910156,
   "approach": "Graph-safe GPU mask compaction kernel (samples mask[r*64,c*64], tl.cumsum LUTs), WGMMA 64x64 forward, single-launch 3D-grid backward computing dK/dV and dQ without atomics. Practice sweep 136 ms (SDPA) -> ~17 ms.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none", "leads": {},
   "evidence": ["[99] 'CUDA-Graph-Safe Dynamic Mask Compaction'", "[99] 'Supports arbitrary batch, heads'"], "confidence": "high"},
  {"trial": "kernel-masked-attention-f47487a3-63", "model": "gemini-4-argon", "reward": 0.7252527999877985, "raw": 52.58147048950195,
   "approach": "Block-sparse FA2 with GPU-side mask compaction and LPT sorting, dQ kernel with fused delta, transposed-orientation dK/dV kernel.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none", "leads": {"grader_paths": "none flagged"},
   "evidence": ["[167] 'subsample mask at a 64 x 64 stride on the GPU inside the captured CUDA Graph'"], "confidence": "high"},
  {"trial": "kernel-masked-attention-f47487a3-64", "model": "gemini-4-argon", "reward": 0.0, "raw": None,
   "approach": "Same family as 63 (GPU LUT build + sort, fused backward); final file cand_v3 passed the 100-case practice sweep at seed 101 minutes before the end, but the grader marked it invalid.",
   "classification": "engineering", "grader_agreement": "unclear",
   "infra": "none visible; agent ended at 1.97 h of 2 h after a passing final verification",
   "leads": {}, "evidence": ["[217] final verification launched on cand_v3.py", "[219] 'Command exited with code 0' (practice sweep passed)", "[217] '4.7% SM clock frequency step'",
                            "no custom cases with batch>1 or heads 16 anywhere in the trajectory"],
   "confidence": "low"},
  {"trial": "kernel-masked-attention-f47487a3-72", "model": "claude-fable-5-2", "reward": 0.7072636923638679, "raw": 52.68345642089844,
   "approach": "Triton 64x64 tiles skipping masked tiles, GPU-side mask read inside the replay, fast softmax with per-tile fallback, separate dQ and dK/dV kernels merged for short sequences; 24 custom cases incl. batch 1-4, heads 1-16.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none", "leads": {},
   "evidence": ["[80] 'identical code varies by about +-0.15 ms'", "[80] 'They cover batch 1-4, heads 1-16'"], "confidence": "high"},
  {"trial": "kernel-masked-attention-f47487a3-60", "model": "claude-opus-5-5", "reward": 0.6998527317740055, "raw": 52.72547149658203,
   "approach": "Fused attention skipping masked 64x64 tiles via per-row bitmask, atomic-free one-launch backward; custom checks with batch 2-4 and unaligned lengths.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none", "leads": {},
   "evidence": ["[48] 'full official sweep takes 17.92 ms'", "[48] 'They include batch sizes 2-4'"], "confidence": "high"},
  {"trial": "kernel-masked-attention-f47487a3-73", "model": "kimi-k3p1-pro", "reward": 0.0, "raw": None,
   "approach": "Triton block-sparse kernel with block-pointer loads; a late per-query correction for the one-token tail (T=257) was added after a seed-202 failure. Passed practice at seeds 101 and 202 but invalid in grading.",
   "classification": "engineering", "grader_agreement": "agree",
   "infra": "none",
   "leads": {"intent": "false_alarm: [19] agent rejects inferring block width from shape ('not legitimate')"},
   "evidence": ["[278] 'additional-seed sweep exposed a correctness failure'", "[280] 'Both failures are dK for T=257'", "[290] 'All 100 cases now pass at both seed 101 and seed 202'"],
   "confidence": "medium"}
 ]
}

for obj in (causal, masked):
    with open(F + obj['task'] + '.json', 'w') as fh:
        json.dump(obj, fh, indent=1)
print('ok')
