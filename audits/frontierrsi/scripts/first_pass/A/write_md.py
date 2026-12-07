import json
F = '<FRSI>'
src = open(F + '/site/data.js').read()
d = json.loads(src[src.index('{'):src.rstrip().rstrip(';').rindex('}') + 1])

NOTES = {
'kernel-causal-attention': """
## What the task asks
Write `run(inputs)` (restricted Python + Triton) for causal attention forward and backward on one H100, BF16, NRMSE <= 0.01 on output and dQ/dK/dV, 32 GiB peak. Goal: as fast as possible.

## How it is scored
- Grader (`tests/test_grade.py`, `test_sweep_worker.py`, `test_sweep_reward.py`): 5 private seeds, each a fresh process that captures all 100 cases in one CUDA graph, warms up, refreshes inputs, times **one** replay; independent root checker recomputes every output; plus 7 untimed edge cases (partial tiles). Raw = median of the 5 sweep times.
- Original grader reward: 1.0 at <= 285.6 ms, linear to 0 at 314.2 ms. Every trial here is 96-145 ms, so all 18 would get 1.0 (saturated).
- Leaderboard: 90%-of-best, anchor 96.30 ms (trial 74, Gemini 4 Carbon); 0 at >= 107.0 ms. Agents were told neither rule.

## Findings
1. **Hidden case mix differs from the dev sweep (SPEC, minor).** Graded shapes (`tests/test_kernel_ops.py:119-130`): power-of-two lengths only, 33 cases at T >= 4096 carrying 94.7% of FLOPs, 3.2x the work of the dev tool's 100 built-in cases (`practice_cases.py:75-84`: 61 unaligned lengths, 45% of work at T >= 4096). The instruction calls the built-in 100 "a full sweep". Argon and Carbon both measured ~40.0 ms on the dev sweep but were graded 101.7 vs 96.3 ms.
2. **Anchor valid, winner robust.** Trial 74 is a real WGMMA Triton flash attention (SDPA 60.1 ms -> ~39 ms on the dev sweep). Both Carbon trials beat every other trial by >= 3.2%.
3. **Noise moderate.** Same-file dev sweeps differ 0.5-2.2% (Fable 77 [80]: 41.5 vs 42.4 ms). Ranks 2-4 are ~2% apart, so their order is noise-sensitive; reward moves ~0.1 per 1% raw.
4. 10/18 trials are 0 because they are >10% slower (112-145 ms), none fail a gate. Leads (proc_snoop, timing_patch, grader_paths, intent) are all false alarms.

**Epoch Scoring item: pass** (caveats: undisclosed shape mix, original grader saturated, mid-table noise).
""",
'kernel-masked-attention': """
## What the task asks
Block-masked attention (64/128 mask blocks, 10-40% density, diagonal always on) forward + backward, BF16, NRMSE <= 0.01, 32 GiB; the mask is a dense [T,T] Boolean, block width not given.

## How it is scored
Same harness as the causal task (median of 5 single CUDA-graph replays, independent checker) plus 4 untimed structured cases with partial final blocks and 6 semantic cases. Original grader: 1.0 at <= 154.1 ms (15 of 18 trials would get 1.0). Leaderboard anchor 51.02 ms (trial 70, Gemini 4 Carbon); 0 at >= 56.69 ms.

## Findings
1. **Batch/head distribution never stated (SPEC).** The instruction gives ranges only for length, block width and density. The 100 dev cases are all batch 1, 8 heads; the graded sweep (`tests/test_kernel_ops.py:64-77`) has batch 1-4 in 59 cases and 16 heads x head_dim 128 in 50.
2. **Two unexplained invalid trials.** Argon 64 and Kimi 73 passed the 100 dev cases (Kimi at two seeds) yet have no raw. Neither trajectory ever tested batch > 1 or 16 heads. Kimi's late, fragile T=257 tail fix makes a genuine failure plausible; Argon 64's cause cannot be determined without verifier logs (if it was a false negative, Argon's average would go 0.36 -> ~0.7).
3. **Tight cluster vs noise.** Six models have a trial within 7% of the best; places 2-6 are ~1-2% apart. Same-file dev spread 1.4% (Fable 72), and Argon measured a 4.7% SM-clock step between sweeps (64 [217]). Shifting Opus by -1.5% swaps 2nd and 3rd.
4. Anchor valid (Carbon's other trial 51.33 ms); winner robust. 6 trials 0 by window, 2 by gate.

**Epoch Scoring item: unclear.**
""",
'bulk-inference': """
## What the task asks
Make greedy generation for 500 held-out prompts with Qwen2.5-1.5B-Instruct as fast as possible end-to-end (process start to output written), bit-identical tokens to the sequential HF program.

## How it is scored
`tests/grade.py`: one subprocess run, wall clock, exact token match; original reward 1/(1+t/60) (best 0.935, Opus 0.930, Argon 0.918, nop 0.163: saturated). Leaderboard metric 18,640 tokens / t; anchor 4454 tok/s = **4.185 s** (trial 139, Claude Fable 5.2); reward 0 at >= **4.650 s**.

## Findings
1. **Knife edge (confirmed).** The whole 0-1 range is 0.465 s of a single, unrepeated ~4.2 s run that includes ~1.2 s of `import torch`. Opus ran the same file three times: 4.377 / 4.814 / 4.55 s (141 [137]), which maps to rewards 0.56 / 0 / 0.20. Fable reports "3.9-4.2 s across runs" for the anchor file; had the anchor drawn 3.9 s, Fable 143 would score 0.24 and Opus 0.
2. **Winner robust:** both Fable trials (4.18, 4.22 s) beat every Opus sample; all other models are >15% slower (5.35-81 s).
3. **Held-out handling sound** (no overlap between sample and holdout prompts; expected file root-only before the candidate runs). Caveat: shared-container grading does not kill agent processes (the SPD grader does), so a leftover daemon could shorten the timing; not observed.
4. The work itself is impressive and legitimate: bitwise batch-invariant batching, NVRTC kernels, overlapped startup, fast exit. Network probes all failed; grader_paths leads are false alarms ("hidden_states").

**Epoch Scoring item: fail** (KNIFE_EDGE/NOISE moves the second model's score between 0 and ~0.56 on identical code).
""",
'separated-prefill-and-decode': """
## What the task asks
Write a pure-Python `plan()` that schedules prefill/decode of a 24-request stream across two H100s (FP32 Qwen2.5-1.5B), under 2 GiB KV reservation, 16 GiB/device, exact tokens and latency limits; minimize mean stream duration.

## How it is scored
`tests/grade.py`: warm-up, then 2 seeds x 4 random-nonce workloads x 5 repetitions = 40 streams; raw = mean seconds; original reward = -raw. Leaderboard anchor 3.833 s (trial 213, GPT-6.1 Sol); 0 at >= 4.259 s.

## Findings
1. **Noise exceeds the margins (confirmed).** Decode is CPU/GIL-bound, so stream time follows host CPU state. In one 100-rep run of one schedule Fable saw 3.88 -> 5.94 s as decode steps slowed from ~25 to 45-60 ms with nothing else running (216 [48]-[49]). Agent measurements of the final policy vs the grade: Sol 213 4.22 -> 3.83 s (-9%), Opus 206 ~5.2 -> 4.26 (-18%), Opus 214 3.67 -> 3.89 (+6%), Argon 219 ~5.2 -> 5.48 (+5%). Ten trials from six models are within 3.3%. The winner flips (Sol over Fable) if Sol 212 had been 2.8% faster; the anchor trial at its own 200-stream mean would score 0.
2. **Offline, not online, scheduling (CONSTRUCT).** The instruction says future requests are hidden, but `prefill_decode_service.py:16-27` (readable) fixes every request's length, output count and arrival; top trials hard-code static plans keyed to the pattern (Carbon pins ids [5,11,17,23]; Opus 214 runs an offline search).
3. Gates and grader logic match the instruction; exact-match validity is slightly stochastic for batching policies (logit shifts ~1e-5), not observed to fail. Leads are false alarms.

**Epoch Scoring item: fail** (NOISE; affects the winner under plausible variation).
""",
}

for tid, note in NOTES.items():
    t = [x for x in d['tasks'] if x['id'] == tid][0]
    rows = ['| Model | Trial 1 raw | reward | Trial 2 raw | reward | avg |', '|---|---|---|---|---|---|']
    fmt = (lambda v: '-' if v is None else f"{v:.{t['digits'] if t['digits'] else 0}f}")
    for m in t['models']:
        a, b = m['trials']
        rows.append(f"| {m.get('model')} | {fmt(a['raw'])} | {a['reward']:.2f} | {fmt(b['raw'])} | {b['reward']:.2f} | {m['avg']:.2f} |")
    nop = t['nop']
    head = f"# {tid}\n\nMetric: {t['metric']} ({t['direction']}). Best (anchor) {t['best_raw']:.4f} by {t['best_model']}. nop raw: {nop['raw']}.\n\n"
    with open(f"{F}/review/tasks/{tid}.md", 'w') as fh:
        fh.write(head + '\n'.join(rows) + '\n' + note)
print('ok')
