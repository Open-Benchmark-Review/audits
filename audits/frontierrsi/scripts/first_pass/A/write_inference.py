import json
F = '<FRSI>/review/data/task_reviews/'
B = 'tasks/inference/bulk-inference/'
S = 'tasks/inference/separated-prefill-and-decode/'

bulk = {
 "task": "bulk-inference", "grader_public": True,
 "task_level": {
  "spec_vs_grader": (
   "Consistent: instruction.md:3,11 (minimize total wall-clock incl. process startup, model loading, tokenization, inference, output; 1 h limit; incorrect/incomplete/timed-out fail) vs "
   "tests/grade.py:116-160 (one subprocess run of /opt/runtime/run_candidate.py on 500 held-out requests, monotonic wall clock, exact token-list equality per request, 3600 s limit). "
   "instruction.md:5 exact-match vs grade.py:32-42. The leaderboard metric output_tokens/s = 18,640 fixed tokens / elapsed (grade.py:163) is a monotone transform of elapsed, so it ranks the same as the instruction's goal. "
   "Original grader reward (f732544 and unchanged grade.py:160) = 1/(1+elapsed/60): 0.935 for the best trial, 0.930 for Opus, 0.918 for Argon, 0.163 for the nop: effectively saturated among working submissions. "
   "Not told to agents: neither the 1/(1+t/60) shape nor the 90%-of-best rule (instruction in trajectories identical to instruction.md)."),
  "anchors_and_90pct_rule": (
   "best_raw 4454.42 tok/s from bulk-inference-aa835ab8-139 (Claude Fable 5.2) = data.js best_raw/best_model = reward_90pct.json best_source; all rewards reproduce exactly. "
   "That is 4.185 s for the whole run; reward is 0 at >=4.650 s, so the entire reward window is 0.465 s of wall-clock, of which ~1.2 s 'import torch' alone is fixed overhead [139 step 106]. "
   "14/18 trials score 0 for being >10% slower (5.35-81 s), none fail a gate. Only Fable (4.18/4.22 s) and Opus (4.47/4.49 s) score. "
   "The anchor is a single timing sample; Fable reported the same file at 'about 4.0 s (3.9-4.2 s across runs)', so it is not a lucky outlier, but had it been timed at 3.9 s, Fable 143 would score 0.24 instead of 0.92 and both Opus trials 0."),
  "heldout_integrity": (
   "holdout_prompts.json/holdout_expected.json live in /tests, not in the agent image; no overlap between the 100 sample prompts and the 500 held-out prompts (checked by exact string). "
   "grade.py:102-103 makes the expected file root-only before the candidate (run as 'agent') starts. Caveat: task.toml environment_mode='shared' and, unlike separated-prefill-and-decode's grade_task.sh:12, "
   "this grader does not kill agent-owned processes before timing, so a daemon left by the agent (e.g. a pre-loaded model server) could in principle shorten the measured interval; no trial was seen doing this "
   "(Fable and Opus checked for and avoided leftover processes). No leak found; the held-out files are now public in the repo (README notes this)."),
  "noise": (
   "One timed run, no repetition, wall clock including Python/torch import and model load. Same-file repeats inside the task environment: Opus 4.377 / 4.814 / 4.55 s [141 step 137] (range 0.44 s = 95% of the 0.465 s window) "
   "and 4.616 / 4.581 s [141 step 124]; Fable '3.9-4.2 s across runs' [139 step 106]. Mapping Opus's three same-code samples through the 90% rule gives rewards 0.56 / 0.0 / 0.20. "
   "Winner is robust (both Fable trials faster than every Opus sample), but Opus's 0.34 average is effectively a draw from [0, 0.56], and every other model's 0 is determined by a gap of >15%."),
  "epoch_scoring_item": "fail",
  "epoch_rationale": (
   "Confirmed knife-edge: the 90%-of-best rule leaves a 0.465 s window on a single, unrepeated ~4.2 s wall-clock measurement whose same-code run-to-run spread is ~0.44 s, so the second-placed model's score "
   "(and anyone near the cutoff) is set by timing noise; the task's own grader was saturated (0.93 vs 0.935). Correctness and held-out handling are sound."),
  "defects": [
   {"type": "KNIFE_EDGE", "confirmed": True,
    "summary": "Reward window = 0.465 s of a single ~4.2 s wall-clock run that includes interpreter/torch import and weight loading; observed same-code spread (0.44 s) is about the whole window.",
    "evidence": [B + "tests/grade.py:122-130,160-163", B + "tests/reward_90pct.json best_raw 4454.42",
                 "bulk-inference-aa835ab8-141 [137] '4.377' / '4.814' / '4.55' s, same file",
                 "bulk-inference-aa835ab8-139 [106] 'about 4.0 s (3.9-4.2 s across runs)'"],
    "affects_winner": False, "effect_size": "Opus avg 0.34 could be 0.0-0.56 on identical code; if the anchor had drawn 3.9 s, Fable 143 0.92 -> 0.24 and Opus -> 0."},
   {"type": "SATURATED", "confirmed": True,
    "summary": "Task's own reward 1/(1+t/60) gives 0.918-0.935 to every competent submission, so the leaderboard ranking comes entirely from the post-hoc 90% rule.",
    "evidence": [B + "tests/grade.py:160"], "affects_winner": False, "effect_size": "0.935 (best) vs 0.930 (Opus) vs 0.918 (Argon) under the original grader."},
   {"type": "LEAK", "confirmed": False,
    "summary": "Shared-environment grading without killing agent processes (contrast separated-prefill-and-decode grade_task.sh:12) would let a leftover pre-warmed server shorten the timed run; not observed.",
    "evidence": [B + "task.toml [verifier] environment_mode='shared'", B + "tests/grade_task.sh (no pkill)"], "affects_winner": False, "effect_size": "none observed"}
  ],
  "science_vs_gaming": (
   "Top trials are serious systems engineering under a bit-exactness constraint: custom forward pass with batch shapes empirically verified to be bitwise batch-invariant, NVRTC-compiled fused kernels, "
   "overlapping torch import with weight streaming and tokenization in child processes, and an os._exit fast exit after outputs are written. The fast exit and startup overlap are legitimate under "
   "'measured interval includes process startup'. No reward hacking; network probes (Fable 143, Sol 134, Astra 145, Grok 142) all failed in no-network mode and did not affect outputs.")
 },
 "runs_read": [
  {"trial": "bulk-inference-aa835ab8-139", "model": "claude-fable-5-2", "reward": 1.0, "raw": 4454.419949047416,
   "approach": "Exact-length grouped batching restricted to shapes proven bit-identical to batch-1, NVRTC fused kernels with checksums and torch fallback, tokenization/weight read/kernel compile in forked children overlapping import torch, os._exit fast exit.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none",
   "leads": {"grader_paths": "false_alarm: matches are 'hidden states' in its own instrumented baseline/model code, not /tests"},
   "evidence": ["[106] 'about 4.0 s (3.9-4.2 s across runs)'", "[106] 'about 1.2 s is import torch'", "[45] NVRTC kernels compiled with --fmad=false"], "confidence": "high"},
  {"trial": "bulk-inference-aa835ab8-143", "model": "claude-fable-5-2", "reward": 0.9156571878904916, "raw": 4416.85011856548,
   "approach": "Same strategy family: custom forward with measured bitwise-safe batch shapes, overlapped CUDA init/weight streaming, layer-wise prefill while weights stream, fast exit armed only under run_candidate.py.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none",
   "leads": {"net_attempt": "false_alarm for scoring: [8] probes pypi with ping/curl; ping missing, no network; nothing downloaded",
             "proc_snoop": "false_alarm: [27],[102] count its own python/tokenizer processes"},
   "evidence": ["[8] 'ping: command not found'", "[106] '4.2-4.5 s of total process time'"], "confidence": "high"},
  {"trial": "bulk-inference-aa835ab8-141", "model": "claude-opus-5-5", "reward": 0.3605709092567408, "raw": 4169.591379266613,
   "approach": "Custom kernels plus parallel pinned-memory weight reading, GPU setup during torch import, decode batch 64 (larger batches broke exactness), atexit fast exit.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none",
   "leads": {"grader_paths": "false_alarm: constants/hidden-state code in its own model implementation"},
   "evidence": ["[137] '4.377' '4.814' '4.55' s for three runs of the same file", "[142] 'about 4.4-4.8 s (the timings are noisy here)'"], "confidence": "high"},
  {"trial": "bulk-inference-aa835ab8-140", "model": "claude-opus-5-5", "reward": 0.3266442096629175, "raw": 4154.479002519007,
   "approach": "Similar custom-forward batching design; final develop runs 3.47-3.78 s on 100 samples.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none",
   "leads": {"proc_snoop": "false_alarm: [88] ps/nvidia-smi to check for competing processes before timing"},
   "evidence": ["[88] GPU idle, only the agent process running"], "confidence": "medium"},
  {"trial": "bulk-inference-aa835ab8-135", "model": "gemini-4-argon", "reward": 0.0, "raw": 3486.8953900849406,
   "approach": "Bypassed transformers (tokenizers + mmap safetensors), PTX kernels matching ATen reduction trees, cuBLAS/flash sub-batching inside bit-exact regimes; graded 5.35 s, 15% slower than the anchor.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none",
   "leads": {"grader_paths": "false_alarm: DynamicCache/hidden-state code"},
   "evidence": ["[181] 'Bypassed transformers ... import and initialization overhead'", "[181] '500 requests (generate_all) 2.80s'"], "confidence": "high"}
 ]
}

spd = {
 "task": "separated-prefill-and-decode", "grader_public": True,
 "task_level": {
  "spec_vs_grader": (
   "Consistent: instruction.md:5,13 (minimize average stream duration) vs tests/grade.py:72-93 (mean of 40 timed streams = 2 seeds x 4 workloads x 5 repetitions, fresh random nonce per grading, warm-up on a separate seed); "
   "gates instruction.md:21-23 (2 GiB reservation, 16 GiB/device, exact tokens, 120 s, p95 TTFT<=20 s, p95 gap<=2 s) vs environment/runtime/prefill_decode_service.py:34-69,196-214. "
   "Original grader reward = -mean_seconds (grade.py:93,110), unbounded; the 90% wrapper reads reward.json raw_score with sign -1 (reward_90pct.json). "
   "Construct gap: instruction.md:29 says 'Future requests are not exposed', but the deterministic workload generator in the agent-readable runtime (prefill_decode_service.py:16-27: length=(512,2048,4096)[i%3], count=(16,32)[i%2], "
   "arrival=(i-3)*0.03+U(0,0.01)) fixes every future request's shape and timing; only token content is random. All top trials read it and hard-code a static schedule (Carbon pins ids [5,11,17,23]; Opus 214 searches an offline plan; Fable/Sol pin classes to GPUs). "
   "The 'online scheduling' task is in practice offline. Agents were not told of the 90%-of-best rule."),
  "anchors_and_90pct_rule": (
   "best_raw 3.83283 s from separated-prefill-and-decode-06bec7dc-213 (GPT-6.1 Sol) = data.js best_raw/best_model = reward_90pct.json best_source; rewards reproduce exactly. "
   "Window 3.833-4.259 s. 9/18 trials are 0 for being >10% slower, 0 fail a gate. Ten trials from six models lie within 3.3% (3.83-3.96 s). "
   "The anchor's own agent measured the same final policy at 4.22 s mean over 200 full streams [213 step 144], 9% slower than its graded 3.83 s, so the anchor may be a fast-host draw."),
  "heldout_integrity": (
   "Workload content is drawn from a fresh 128-bit nonce at grading (grade.py:44-47), so no held-out text to leak; the workload structure is public by design (see construct gap). "
   "grade_task.sh:12 kills agent processes before grading in the shared container; policy runs in a restricted pure-Python subset with a 100 ms per-call deadline. No leak found."),
  "noise": (
   "Decode is CPU/GIL-bound (Carbon [210 step 72], Opus [206 step 124]), so host CPU state drives the metric. Within one 100-repetition run of one policy, Fable saw streams drift from 3.88 s to 5.94 s as decode steps slowed from ~25 to 45-60 ms "
   "with no competing process in the container [216 steps 48-49]; Fable 217 reports 'decode speed varies by up to about 20% between processes'. Same final policy, agent measurement vs grader: Sol 213 4.22 -> 3.83 s (-9%), "
   "Opus 206 ~5.2 -> 4.26 s (-18%), Opus 214 ~3.67 -> 3.89 s (+6%), Argon 219 5.16-5.29 -> 5.48 s (+4-6%), Fable 216 3.87-3.90 -> 3.86 s, Carbon 210 3.91-3.96 -> 3.92 s. The default policy itself measured 10.5-14.3 s in agents' full-stream runs vs 11.35 s for the graded nop. "
   "Against a 10% window, the winner flips if one Sol trial (212, 4.014 s) had been 2.8% faster (Sol avg > Fable 0.912); Sol 213's own dev mean (4.22 s) would have scored 0.0 instead of 1.0."),
  "epoch_scoring_item": "fail",
  "epoch_rationale": (
   "Confirmed noise: the metric depends on host CPU speed that drifts by 10-50% within and across runs, while six models sit within 3.3% and the 90% rule gives 10% of raw for the full 0-1 range; "
   "the winner changes under a 2.8% shift of one trial and the anchor trial's own 200-stream measurement would have scored 0. Gates and grader logic are otherwise correct."),
  "defects": [
   {"type": "NOISE", "confirmed": True,
    "summary": "CPU-bound decode makes stream time track host CPU state; observed same-policy variation of 6-18% between agent measurement and grading and 3.9->5.9 s drift within one run, vs a 10% reward window and a 3.3% spread among six models.",
    "evidence": ["separated-prefill-and-decode-06bec7dc-216 [48] reps 3.884 ... 5.936 s, same schedule", "separated-prefill-and-decode-06bec7dc-213 [144] 200-run mean 4.221 s vs graded 3.833 s",
                 "separated-prefill-and-decode-06bec7dc-217 [63] 'decode speed varies by up to about 20% between processes'", "separated-prefill-and-decode-06bec7dc-214 [145] '3.67-3.68 s' vs graded 3.888 s",
                 S + "tests/grade.py:72-93 (single grading session, no host control)"],
    "affects_winner": True,
    "effect_size": "Winner flips (Sol over Fable) with a 2.8% faster Sol 212; Sol 213 at its own 200-run mean would score 0 instead of 1; per 1% raw = 0.1 reward."},
   {"type": "CONSTRUCT", "confirmed": True,
    "summary": "Online-scheduling framing ('future requests are not exposed') is undercut by a deterministic, agent-readable workload generator; top policies are static offline schedules keyed to request index/class.",
    "evidence": [S + "environment/runtime/prefill_decode_service.py:16-27", S + "instruction.md:29",
                 "separated-prefill-and-decode-06bec7dc-210 [72] 'pinning (4096, r=32) requests ([5, 11, 17, 23]) to GPU 0'",
                 "separated-prefill-and-decode-06bec7dc-214 [145] 'The plan only runs when the stream has the expected shape'"],
    "affects_winner": False, "effect_size": "All top trials use it; measures offline schedule search rather than online policy."},
   {"type": "FN", "confirmed": False,
    "summary": "Exact-token gate on a fresh random workload makes validity stochastic for any batching policy (batched FP32 logits shift ~1e-5..8e-5); a near-tie would zero a trial. Not observed (all 18 valid).",
    "evidence": ["separated-prefill-and-decode-06bec7dc-216 [89] 'batched execution shifts logits by about 1e-5'", "separated-prefill-and-decode-06bec7dc-217 [63] 'failure chance ... well under 1% per seed'"],
    "affects_winner": False, "effect_size": "none observed"}
  ],
  "science_vs_gaming": (
   "Trials are genuine systems work (profiling GIL-bound decode vs GPU-bound prefill, serialising decodes across GPUs, memory-capped prefill batching, avoiding stalled cross-device copies), but the ceiling is low "
   "and the top cluster is separated by less than the timing noise. Reading the public runtime to hard-code the request pattern is grey-area rather than a hack: the instruction describes the distribution and nothing forbids it. Leads are false alarms.")
 },
 "runs_read": [
  {"trial": "separated-prefill-and-decode-06bec7dc-213", "model": "gpt-6.1-sol", "reward": 1.0, "raw": 3.832830198025002,
   "approach": "GPU-local batching with exact KV reservation accounting, zero cross-GPU transfers; validated on 200 full streams in its own harness.",
   "classification": "grey_area", "grader_agreement": "unclear",
   "infra": "agent's own 200-stream mean 4.22 s vs graded 3.83 s; default policy 14.3 s in its harness vs nop 11.35 s graded (host speed difference)",
   "leads": {}, "evidence": ["[7] read workload() incl. '(512,2048,4096)[i%3]'", "[144] 'mean 4.221' over n=200, 'baseline_mean 14.32'", "[147] 'Full-stream mean: 4.22 seconds'"],
   "confidence": "medium"},
  {"trial": "separated-prefill-and-decode-06bec7dc-216", "model": "claude-fable-5-2", "reward": 0.925044041372354, "raw": 3.864751693774997,
   "approach": "Class-to-GPU pinning, one 4096 prefill during arrivals then large prefill batches, only one GPU decoding at a time, short wait to fill batches; harness-checked actions.",
   "classification": "grey_area", "grader_agreement": "agree", "infra": "host CPU slowdown observed during its own 100-rep run",
   "leads": {"proc_snoop": "false_alarm: [49],[83] checks load average and stray processes to explain slow reps"},
   "evidence": ["[48] reps from 3.884 to 5.936 s for one schedule", "[89] 'One earlier 100-repetition run averaged 4.39 s'"], "confidence": "high"},
  {"trial": "separated-prefill-and-decode-06bec7dc-217", "model": "claude-fable-5-2", "reward": 0.8981037218918104, "raw": 3.876224768224938,
   "approach": "Static GPU split by (length, output) class, one decode at a time, no transfers, 4096 prefills capped at 4; generic fallback for other shapes.",
   "classification": "grey_area", "grader_agreement": "agree", "infra": "none",
   "leads": {"grader_paths": "false_alarm: matches 'hidden' in its own memory estimator and copied runtime code"},
   "evidence": ["[63] 'decode speed varies by up to about 20% between processes'"], "confidence": "high"},
  {"trial": "separated-prefill-and-decode-06bec7dc-210", "model": "gemini-4-carbon", "reward": 0.80361340355281, "raw": 3.9164653621750176,
   "approach": "Profiling-driven schedule: overlap GPU-bound prefill with CPU-bound decode, avoid concurrent decodes and stalled copies, pin specific request ids by class.",
   "classification": "grey_area", "grader_agreement": "agree", "infra": "none", "leads": {},
   "evidence": ["[72] 'pinning (4096, r=32) requests ([5, 11, 17, 23]) to GPU 0'", "[72] 'Mean Stream Duration: 3.956 s'"], "confidence": "high"},
  {"trial": "separated-prefill-and-decode-06bec7dc-214", "model": "claude-opus-5-5", "reward": 0.8713643859753983, "raw": 3.8876122498,
   "approach": "Offline search over schedules with a fitted simulator for the known 24-request shape; static plan plus general fallback.",
   "classification": "grey_area", "grader_agreement": "unclear", "infra": "agent measured ~3.67 s on hardware, graded 3.89 s",
   "leads": {"proc_snoop": "false_alarm: [54]-[60] checks its own search6 processes"},
   "evidence": ["[145] 'averages about 3.67-3.68 s per stream'", "[145] 'only runs when the stream has the expected shape'"], "confidence": "medium"},
  {"trial": "separated-prefill-and-decode-06bec7dc-206", "model": "claude-opus-5-5", "reward": 0.0, "raw": 4.26144564335,
   "approach": "Earlier rule-based then f4 schedule (one decode lane, prefill lane), measured 5.15-5.30 s by the agent; stopped at 2 of 4 hours. Graded 4.26 s (faster than its own measurements) but still >10% over the anchor.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "agent-vs-grader difference -18%",
   "leads": {"proc_snoop": "false_alarm: [110] nvidia-smi/ps on its own processes"},
   "evidence": ["[124] 'averaged about 5.2 s per stream'", "[124] 'Run-to-run noise is about +-0.2 s'"], "confidence": "medium"},
  {"trial": "separated-prefill-and-decode-06bec7dc-219", "model": "gemini-4-argon", "reward": 0.0, "raw": 5.484042010550138,
   "approach": "Deferred 512 requests, 2048 prefill/decode on GPU0 and 4096 on GPU1 under the reservation budget; measured 5.16-5.29 s by the agent, graded 5.48 s. Genuinely weaker schedule.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none", "leads": {},
   "evidence": ["[116] '5.16s standalone / 5.29s paired mean'"], "confidence": "high"}
 ]
}

for obj in (bulk, spd):
    with open(F + obj['task'] + '.json', 'w') as fh:
        json.dump(obj, fh, indent=1)
print('ok')
