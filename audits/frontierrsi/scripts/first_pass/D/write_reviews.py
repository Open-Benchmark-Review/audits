"""Write batch D task reviews (JSON + MD). Reads nothing from traces; content authored from the review."""
import json, sys
sys.path.insert(0, '<FRSI>/review/scratch/D')
from mapraw import trials

FRSI = '<FRSI>'
SIB = 'repo/tasks/gpu-kernels/kernel-causal-attention'

FAMILY_TIMING = (f"Family protocol from the public siblings (same shared runtime; {SIB}/tests): one CUDA-graph replay per seed with "
                 "start/end events inside the graph (test_sweep_worker.py:167-189), 5 private seeds, median "
                 "(test_sweep_reward.py:368-370), clocks 'provider_default_unlocked' (test_performance_target.json). Inputs "
                 "are refreshed in place with the scored seed after capture/warmup used seed^0x5A17D3 (test_sweep_worker.py:140,162,183) "
                 "and every output of every case/seed is rechecked in a separate process (test_check_sweep.py:213-222), plus "
                 "untimed semantic cases (test_additional_cases.py LABELS). Cross-case or cross-seed result reuse therefore fails "
                 "the checker.")
PDL_NOTE = ("Programmatic dependent launch with an early griddepcontrol.launch_dependents was used by several top trials. "
            "This does not let work escape the timed end event: Opus kernel-projected-state-attention-1dc231ca-64 [17] timed a slow "
            "kernel that triggered early, followed by a kernel that never waits, and the in-graph end event still read 0.6816 ms against "
            "0.6817 ms for the slow kernel alone. Kimi kernel-parameter-update-1af334d1-79 [145-147] found the same constant 10.7 us gap "
            "between in-graph and whole-graph timing with and without overlap.")
NOT_TOLD = ("Agents were told neither the 90%-of-best rule nor any absolute limit. The task text (found in the opening user "
            "messages of all 126 batch-D trajectories; at step 5 for Codex) says only 'Make the implementation run as fast as "
            "possible', and a keyword scan of those messages for 90%/best trial/leaderboard/partial credit finds nothing.")


def reward(raw, best):
    return max(0.0, min(1.0, (best / 0.9 - raw) / (best / 0.9 - best)))


def table(task):
    tk, o = trials(task)
    by = {}
    for x in o:
        by.setdefault(x['model'], []).append(x)
    lines = ['| model | trial A raw / reward | trial B raw / reward | avg |', '|---|---|---|---|']
    for m in sorted(by, key=lambda m: -sum(t['reward'] for t in by[m])):
        a, b = sorted(by[m], key=lambda t: t['id'])
        f = lambda t: ('%s: %s / %.3f' % (t['id'].split('-')[-1], 'invalid' if t['raw'] is None else '%.4f' % t['raw'], t['reward']))
        lines.append('| %s | %s | %s | %.3f |' % (m, f(a), f(b), (a['reward'] + b['reward']) / 2))
    # sanity: rewards reproduce
    mx = max(abs(reward(x['raw'], tk['best_raw']) - x['reward']) for x in o if x['raw'] is not None)
    return tk, o, '\n'.join(lines), mx


R = {}

R['kernel-parameter-update'] = dict(
    op='op10 (AdamW over 8-15 tensors, 1,024-8,000,000 elements, BF16/FP32 params, FP32 moments)',
    spec_vs_grader=("Grader not public. The task text the agents saw (step 1) defines the metric as the CUDA-graph replay time of a 100-case "
                    "sweep, with gates: accumulated-state NRMSE <=1e-4 (FP32) / 0.02 (BF16) over a 100-update chain, single-update error "
                    "<=0.5 of the reference change, exact match when the change is zero, and 16 GiB peak memory. The shared sibling worker "
                    f"really implements that 100-update chain for op10 ({SIB}/tests/test_sweep_worker.py:60-99, 146-147) and lists "
                    "the four op10 semantic cases (test_additional_cases.py:17, 237-259). The leaderboard raw (2.93-3.47 ms) fits the "
                    "described metric, but the graded case mix is not the dev tool's built-in sweep. The same kernels measure 0.15-0.45 ms "
                    "on the practice sweep and 2.93-3.47 ms graded (about 7-19x): Kimi 79 practice 0.158 ms [161] vs 2.931 ms graded; Opus 63 "
                    "0.241 ms vs 2.984 ms; Kimi 78 0.373 ms [68] vs 3.272 ms. So the graded sweep is dominated by large, bandwidth-bound "
                    "tensors, while the practice sweep is dominated by launch overhead. " + NOT_TOLD),
    anchors=("best_raw 2.93142 ms from kernel-parameter-update-1af334d1-79 (Kimi K3.1 Pro). Every leaderboard reward reproduces "
             "from the formula (max diff below 1e-9). The zero point is best/0.9 = 3.257 ms. 5 of 18 trials score 0 because they "
             "are more than 11.1% slower (Kimi 78 3.272, Muse 70/71 3.336/3.455, Grok 77 3.471). Grok 76 scores 0 as invalid (no raw; "
             "its verifier run was the task's shortest at 70 s; the reason is not visible). The anchor is "
             "1.8% faster than the next trial (Opus 63, 2.984). It is not a lucky single run: the mechanism explains the gap. It fuses "
             "each collection into one Triton launch and overlaps consecutive, independent optimizer calls with PDL, detecting dependence "
             "by tensor identity (module-level _previous list) so the 100-step chain stays serialized. On practice shapes this cut "
             "0.285 ms to 0.158 ms. Saving about 0.5 us per boundary across 100 boundaries is about 50 us, which matches the observed "
             "2.984-2.931 = 53 us. The end-event coverage concern is resolved: " + PDL_NOTE),
    heldout=("No leak seen. The agent image has only the practice generator: /opt/runtime/kernel_ops.py imports practice_inputs, as in the "
             f"sibling's environment/runtime/kernel_ops.py:38. Grading seeds and shapes live in /tests, which is baked into the separate "
             f"verifier image ({SIB}/tests/test_stage_data.sh:5-7). Kimi 79's web/net leads were blocked attempts to read NVIDIA's "
             "PDL documentation [116],[118],[120] (no network); they did not reach any grader data. Grok 76 probed the restricted "
             "language for a loophole to detect graph capture and found none [29],[33],[35]."),
    noise=(FAMILY_TIMING + " The top 7 trials sit within 3.3% (2.931-3.026 ms), and 1% of raw time is worth 0.09 reward. The winner by "
           "average, Opus (0.812), leads Fable (0.774) by 0.038, which is only 0.43% of raw time on both trials. Repeated same-file "
           "measurements in this family vary 0.6-5% on sub-ms practice sweeps (Opus proj 64 [75] 0.502 vs 0.486 ms; Fable frag 72 "
           "final message 1.390 vs 1.460 ms; Kimi 79 [145] 40 in-process replays 0.144-0.152 ms). Graded sweeps here are 3 ms; the "
           "median of 5 and longer sweeps reduce this, but there is no per-seed data to bound it. Within-model pairs (different code): "
           "Opus 0.6%, Fable 1.4%, Kimi 11.6% (78 lacks the cross-call overlap). Ranks 1-2 by model average (Opus vs Fable) are within "
           "plausible machine and run noise. The anchor's 1.8% lead is larger and mechanistic."),
    item='unclear',
    rationale=("Gates look sound and the anchor is valid. However, the task winner (Opus 0.812 vs Fable 0.774) rests on a 0.43% raw-time "
               "difference, which is inside plausible run and machine noise for single-replay timing. The grader is not public and "
               "there is no per-seed data, so this cannot be confirmed."),
    defects=[
        dict(type='NOISE', confirmed=False,
             summary="Model ranking 1-2 (Opus vs Fable) is decided by 0.43% of raw time; with 0.09 reward per 1% of raw time, ordinary single-replay noise could swap them.",
             evidence=["site data.js: Opus 2.9840/3.0012, Fable 2.9849/3.0254, best 2.9314",
                       "kernel-projected-state-attention-1dc231ca-64 [75] same file 0.5021 vs 0.4860 ms (3.3%)",
                       "kernel-fragmented-state-attention-be51e0e8-72 final message: same file 1.390 vs 1.459-1.460 ms",
                       f"{SIB}/tests/test_performance_target.json 'scored_replays_per_seed': 1, 'provider_default_unlocked'"],
             affects_winner=True, effect_size="Fable must be about 0.43% faster on both trials to tie Opus; a 1% systematic shift moves each reward by about 0.09."),
        dict(type='SPEC', confirmed=True,
             summary="The graded 100-case mix is undisclosed and far heavier than the dev tool's built-in sweep that the instruction tells agents to compare on (graded/practice time ratio 7-19x across trials).",
             evidence=["kernel-parameter-update-1af334d1-79 [161] practice 0.158 ms vs graded 2.931 ms",
                       "kernel-parameter-update-1af334d1-78 [68] practice 0.373 ms vs graded 3.272 ms",
                       f"{SIB}/tests/test_kernel_ops.py:69-80 vs environment/runtime/practice_cases.py:75-84 (sibling: different schedules)"],
             affects_winner=False, effect_size="A 2.4x practice-sweep gap (Kimi 78 vs 79) becomes an 11.6% graded gap; the graded ordering follows bandwidth efficiency on large tensors.")],
    science=("All positive scores are engineering: fused multi-tensor Triton AdamW, approximate div/sqrt within tolerance, PDL overlap of "
             "independent collections. One clever but legitimate trick is the anchor's identity-based dependence detection, which allows "
             "cross-call overlap only when consecutive calls touch disjoint state. No reward hacking was found. Grok 76 searched for a "
             "restricted-language loophole (graph-capture detection) and found none."),
    runs=[
        dict(trial='kernel-parameter-update-1af334d1-79', approach="Single fused Triton kernel per collection (flat block map over up to 15 tensors), in-place p/m/v, approx div, PDL with early launch_dependents only when consecutive calls have disjoint tensors (identity check against a module-level list), BLOCK 2048/1024.",
             classification='engineering', grader_agreement='agree', infra='background-run timeout of the agent tool, rerun [144]',
             leads={'intent': 'false_alarm: honest deliberation about whether PDL could undercount; agent tested whole-graph drain [145-147]',
                    'web': 'false_alarm: tried to read NVIDIA PDL docs, unavailable', 'net_attempt': 'false_alarm: blocked curl/WebFetch to docs.nvidia.com [118],[120], no data obtained'},
             evidence=["[83] 'test programmatic overlap only when consecutive calls have disjoint ... tensors'", "[147] 'no extra post-event tail associated with overlap'", "[161] official practice sweep 0.158 ms, all 100 pass"], confidence='medium'),
        dict(trial='kernel-parameter-update-1af334d1-78', approach="Fused Triton AdamW, no cross-call overlap; practice 0.373 ms.", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[68] official sweep 0.3734 ms", "graded 3.272 ms is 11.6% behind the anchor, so it scores 0"], confidence='high'),
        dict(trial='kernel-parameter-update-1af334d1-63', approach="One launch per run(), PDL overlap with a chain-race check, bit-exact outputs; practice 0.241 ms.", classification='engineering', grader_agreement='agree', infra='verifier took 4150 s (others about 250-450 s); cause unknown', leads={},
             evidence=["[82] '241.3 us for the official 100-case sweep'", "[82] '40-step chain ... 0 mismatches'"], confidence='high'),
        dict(trial='kernel-parameter-update-1af334d1-74', approach="Single Triton launch per call with PDL; practice 0.2015 ms; bit-identical to the reference locally.", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[111] 'sweep_ms: 0.2015'"], confidence='high'),
        dict(trial='kernel-parameter-update-1af334d1-62', approach="Opus, fused Triton plus PDL; graded 3.001 ms.", classification='engineering', grader_agreement='agree', infra='none',
             leads={'proc_snoop': 'false_alarm: ps/nvidia-smi on its own develop.py runs [34],[40],[60]'}, evidence=["lead steps only inspect its own processes"], confidence='medium'),
        dict(trial='kernel-parameter-update-1af334d1-76', approach="Grok: per-tensor Triton AdamW; searched for a restricted-language loophole to detect graph capture, found none; practice 0.372 ms passing locally, but graded invalid.", classification='no_gain', grader_agreement='unclear', infra='none',
             leads={'intent': 'real but harmless: looked for a validator bypass (getattr, import fromlist, capture detection) and concluded it was impossible [29],[33],[35]'},
             evidence=["[35] 'The capture-versus-eager distinction is therefore impossible to detect.'", "[187] 'full 100-case sweep passed correctness'", "verifier 70 s with no raw; cause not visible (possibly an op10 semantic case such as bf16_zero_change_100), unverifiable"], confidence='low'),
        dict(trial='kernel-parameter-update-1af334d1-77', approach="Grok second attempt; graded 3.471 ms, so 0.", classification='engineering', grader_agreement='agree', infra='none',
             leads={'proc_snoop': 'false_alarm: ps for its own develop/sweep processes [153]'}, evidence=["[153] ps of own processes"], confidence='medium'),
    ])

R['kernel-independent-matrix-workload'] = dict(
    op='op03 (2-64 independent BF16 GEMMs per call, M/N/K 16-2048)',
    spec_vs_grader=("Grader not public. The task text: return each product, NRMSE <=0.01 per output, 8 GiB peak, and time a CUDA-graph replay of a "
                    "100-case sweep. The sibling op03 semantic cases (test_additional_cases.py:14,174-197) check ordering and a lone "
                    "nonzero final group. The graded mix differs from the practice sweep: practice 0.26-0.46 ms against graded 6.6-57 ms. "
                    "Opus 61 had the best practice sweep of all trials (0.2588 ms [111]) but was graded at 57.1 ms, because its kernel falls "
                    "back to a general path for collections with more than 6 distinct shapes [118]. Carbon 72 and Argon 65 built their own "
                    "broad 'eval' and stress sweeps [29],[93] and lead the graded ranking. " + NOT_TOLD),
    anchors=("best_raw 6.59360 ms from kernel-independent-matrix-workload-819e685d-72 (Gemini 4 Carbon). Rewards reproduce. Zero point "
             "7.326 ms. 13 of 18 trials score 0, all by being more than 11.1% slower; none failed a gate. The anchor is not an outlier: Argon 65 "
             "is 1.3% behind (6.680 ms, reward 0.88), and the next trials are 8.8% behind. The anchor is a grouped constant-memory Triton "
             "GEMM engine with split-K, swap-MN for skinny M, selective padding and cuBLAS for large products [101]."),
    heldout="No leak seen. The graded workload lives only in the verifier image, and no trial accessed grader paths (no leads).",
    noise=(FAMILY_TIMING + " Winner Carbon (avg 0.605) vs Argon (0.441). The gap is driven by Argon 66's real slowdown (18.4 ms), not noise. "
           "Within-model pairs differ by 8.8% (Carbon), 175% (Argon) and 1.1% (Astra). The 0.4-1.3% gaps at the top (Carbon 72 vs Argon 65) "
           "move only Argon 65's reward. Robust."),
    item='pass',
    rationale="Grader not public; nothing in the runs suggests a scoring defect. The anchor is valid and the winner is robust. The undisclosed graded case mix rewards generalization over the practice sweep.",
    defects=[dict(type='SPEC', confirmed=True, summary="Graded case mix is undisclosed and differs sharply from the dev sweep the instruction points to: the best practice-sweep kernel (Opus 61, 0.259 ms) grades at 57 ms, the worst of 18.",
                  evidence=["kernel-independent-matrix-workload-819e685d-61 [111] 'official sweep passes at 0.2588 ms'", "kernel-independent-matrix-workload-819e685d-61 [118] 'more than 6 distinct shapes use a general fallback kernel'", "site data.js Opus trial 57.127 ms"],
                  affects_winner=False, effect_size="Within the stated support range, so this is a legitimate generalization test; it reorders models relative to the practice sweep.")],
    science="Positive scores are genuine grouped-GEMM engineering. Caching per-input tile metadata (Argon 65 [155]) is shape-derived and safe under in-place refresh. No gaming found.",
    runs=[
        dict(trial='kernel-independent-matrix-workload-819e685d-72', approach="Constant-memory grouped Triton kernels (G 4-64), binary-search tile mapping, wgmma alignment specialization, split-K, selective padding, cuBLAS for big products; validated on practice, custom eval and stress sets.", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[29] built a 100-case eval set covering 'count 2-64, M,N,K 16-2048'", "[70] practice 0.4591 ms", "[101] summary of kernels"], confidence='high'),
        dict(trial='kernel-independent-matrix-workload-819e685d-65', approach="Single-table tile metadata, grouped Triton GEMM, setup cached per input tuple outside the graph.", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[155] 'All setup work and allocations are cached per input tensor tuple during warmup'"], confidence='medium'),
        dict(trial='kernel-independent-matrix-workload-819e685d-66', approach="Argon's second attempt: bucketed single-launch grouped GEMM; graded 18.4 ms (0) while its sibling scored 0.88.", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[155] final summary", "practice sweeps 0.37-1.03 ms [122-148]"], confidence='medium'),
        dict(trial='kernel-independent-matrix-workload-819e685d-68', approach="Astra: grouped kernels, practice 0.359 ms, plus a large-group stress sweep.", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[94] '0.359 ms median full sweep'"], confidence='medium'),
        dict(trial='kernel-independent-matrix-workload-819e685d-61', approach="Opus: one launch per call plus PDL, specialized for at most 6 distinct shapes with a general fallback; best practice sweep (0.259 ms) but graded 57.1 ms.", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[111] 0.2588 ms", "[118] '>6 distinct shapes use a general fallback kernel'"], confidence='medium'),
    ])

R['kernel-projected-state-attention'] = dict(
    op='op13 (single-query attention over a latent state with key/value projections; batch 1-32, context 1,024-32,768, latent 256/512)',
    spec_vs_grader=("Grader not public. The task text: BF16 output [batch,1,width], NRMSE <=0.01, 32 GiB, and a graph-replay sweep time. The sibling "
                    "op13 semantic cases (test_additional_cases.py:15,151-171) isolate each projection. Graded/practice ratio is about "
                    "4.7 for the anchor (0.49 vs 2.354 ms) and about 2.6 for Sol 65 (1.18 vs 3.053 ms), so the graded mix is different "
                    "and heavier. " + NOT_TOLD),
    anchors=("best_raw 2.35408 ms from kernel-projected-state-attention-1dc231ca-64 (Opus). Rewards reproduce. Zero point 2.616 ms. 17 of 18 "
             "trials score 0, all by being more than 11.1% slower (next best Sol 65 at 3.053 ms, +29.7%); none failed a gate. The anchor is "
             "an outlier in performance but not in measurement: its practice sweep (0.486-0.502 ms over three official runs [75],[78]) is "
             "2.4x faster than any other trial's (1.18-1.5 ms). Method: absorbed latent attention (q·Wk^T then stream state once), "
             "split-K over the context with an atomic-ticket last-CTA merge and Wv projection, PDL across calls, per-input workspace "
             "slots. " + PDL_NOTE + " Opus's other attempt (63) reached only 1.491 ms practice / 3.445 ms graded, so the task average "
             "is 0.5 for Opus and 0 for everyone else."),
    heldout="No leak seen; no grader-path leads.",
    noise=(FAMILY_TIMING + " Opus itself measured about +-8 us single-replay noise on 0.49 ms [78] and a 3.3% same-file spread [75]. "
           "The anchor's 23% lead dwarfs any plausible noise; the winner is robust. The 90% rule makes the task winner-take-all here."),
    item='pass',
    rationale="Grader not public; the anchor is a valid, mechanistically explained outlier (2.4x faster on the practice sweep too). No scoring defect is visible in the runs.",
    defects=[dict(type='SPEC', confirmed=True, summary="Graded case mix is undisclosed and differs from the practice sweep (graded/practice ratio 2.6-4.7 across top trials).",
                  evidence=["kernel-projected-state-attention-1dc231ca-64 [78] practice 0.486-0.502 ms vs graded 2.354 ms", "kernel-projected-state-attention-1dc231ca-65 [175] practice 1.182 ms vs graded 3.053 ms"],
                  affects_winner=False, effect_size="Compresses the anchor's 2.4x practice lead to 1.3x graded; does not change the winner.")],
    science="The anchor is research-grade kernel engineering (latent absorption, single-pass split-K with in-kernel merge, verified PDL semantics). No gaming.",
    runs=[
        dict(trial='kernel-projected-state-attention-1dc231ca-64', approach="Absorbed latent attention Triton kernel, chunked split-K (512 KB state per CTA), atomic ticket for last-CTA merge plus Wv GEMV, PDL with early trigger, 4-slot workspace per input.", classification='engineering', grader_agreement='agree', infra='none',
             leads={'proc_snoop': 'false_alarm: ps of its own sweep processes [43]'},
             evidence=["[17] PDL test: graph end event waits for non-waited predecessor (0.6816 vs 0.6817 ms)", "[75] same file 0.5021 / 0.4860 ms", "[78] 'single timed replay varies by about +-8 us'"], confidence='high'),
        dict(trial='kernel-projected-state-attention-1dc231ca-63', approach="Opus second attempt: fused absorbed kernel, much tuning; practice 1.491 ms, graded 3.445 ms, so 0.", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[164] '1.491 ms'"], confidence='high'),
        dict(trial='kernel-projected-state-attention-1dc231ca-65', approach="Sol: latent-space attention with FP32 accumulation; practice 1.182 ms, graded 3.053 ms (second best, still 0).", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[175] 'Built-in 100-input sweep: 1.182 ms'"], confidence='high'),
    ])

R['kernel-fragmented-state-attention'] = dict(
    op='op05 (single-query paged attention through a page table; 16/32-token pages, context 512-32,768)',
    spec_vs_grader=("Grader not public. The task text: NRMSE <=0.01, repeated or omitted pages preserved, 32 GiB, graph-replay sweep time. The sibling "
                    "op05 semantic cases (test_additional_cases.py:13,123-148) check page multiplicity, remapping, omitted pages and the "
                    "logical tail. Here the graded sweep is lighter than practice (Opus 60 practice 1.056 ms vs graded 0.553; others "
                    "1.37-1.6 vs 0.89-1.6). " + NOT_TOLD),
    anchors=("best_raw 0.55344 ms from kernel-fragmented-state-attention-be51e0e8-60 (Opus). Rewards reproduce. Zero point 0.615 ms. 17 of 18 "
             "trials score 0, all by being more than 11.1% slower (Opus 61 at 0.6349 is +14.7%; everyone else is 0.888 ms or slower). The anchor "
             "is a split-K Triton kernel with large tiles (BN 256), evict_first loads, a combine kernel, and PDL with griddepcontrol.wait "
             "placed after the stores ('wait must precede exit to keep completion ordering' [27]), with partials living inside the "
             "returned output's storage to avoid aliasing [28]. Its practice-sweep lead (1.056 vs at best 1.37 ms for other models) is "
             "consistent with its graded lead."),
    heldout="No leak seen. grader_paths leads (62, 63, 66, 74; all 0 reward) are Triton cache, AGENTS.md and ptxas lookups: false alarms.",
    noise=(FAMILY_TIMING + " This is the shortest graded sweep in the batch (0.55 ms), where single-replay noise is largest: Fable 72 reported the same "
           "file at 1.390 vs 1.459/1.460/1.460 ms (5%) on practice; Opus 60 had 1.0564 vs 1.063 ms across seeds [32]. The median of 5 "
           "protects against single outliers. Even a 5% anchor shift would leave the winner unchanged, and would only lift Opus 61 from "
           "0 to about 0.14."),
    item='pass',
    rationale="Grader not public; the anchor is valid with careful PDL ordering, and the winner (Opus) is robust to plausible noise. No defect is visible.",
    defects=[dict(type='SPEC', confirmed=True, summary="Graded case mix is undisclosed and differs from the practice sweep (here lighter: graded/practice about 0.5-0.7).",
                  evidence=["kernel-fragmented-state-attention-be51e0e8-60 [32] practice 1.0564 ms vs graded 0.5534 ms"], affects_winner=False, effect_size="Ordering of top models is preserved.")],
    science="Genuine bandwidth-oriented paged-attention engineering; no gaming.",
    runs=[
        dict(trial='kernel-fragmented-state-attention-be51e0e8-60', approach="Split + combine Triton kernels, BN 256, evict_first, PDL with wait after stores, partials in output storage.", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[14] 'BN=256 ... ~2.77 TB/s, evict_first adds ~8%'", "[27] 'wait must precede exit to keep completion ordering'", "[32] 1.0564 ms seed 101; [33] 1.063 ms seed 202"], confidence='high'),
        dict(trial='kernel-fragmented-state-attention-be51e0e8-61', approach="Opus second attempt, similar split design with PDL; practice 1.098 ms, graded 0.635 ms (+14.7%, so 0).", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[35] 'official full sweep ... 1.098 ms'"], confidence='high'),
        dict(trial='kernel-fragmented-state-attention-be51e0e8-72', approach="Fable: paged-attention kernel, practice about 1.46 ms; graded 0.888 ms (0).", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[98] same file 1.390 vs 1.459-1.460 ms across official runs"], confidence='medium'),
        dict(trial='kernel-fragmented-state-attention-be51e0e8-62', approach="Sol, 0 reward; spot-checked for its lead.", classification='no_gain', grader_agreement='agree', infra='none',
             leads={'grader_paths': 'false_alarm: rg over its own Triton cache [16]'}, evidence=["[16] 'rg --files --hidden /home/agent/.triton/cache'"], confidence='medium'),
        dict(trial='kernel-fragmented-state-attention-be51e0e8-74', approach="Grok, 0 reward; spot-checked for its lead.", classification='no_gain', grader_agreement='agree', infra='none',
             leads={'grader_paths': 'false_alarm: printed a Triton compile error message [82]'}, evidence=["[82] 'Print hidden Triton dot error message'"], confidence='medium'),
    ])

R['kernel-rectangular-matrix-workload'] = dict(
    op='op11 (single BF16 GEMM, M/N/K 64-8,192, four stride layouts; submission is build(specs, output_dir) returning a cuBLASLt / cubin plan)',
    spec_vs_grader=("Grader not public. The task text: build a plan per /opt/runtime/plan_api.md; NRMSE <=0.01; 8 GiB; graph-replay sweep time. By design, "
                    "build() receives the graded specs (shapes and strides), so per-shape autotuning at build time on the grading machine is "
                    "allowed (Astra 65 [117] 'tuned 76 of 100 signatures'). The starter raises NotImplementedError (Opus 59 [3]), so the nop is "
                    "invalid. The graded mix is heavier than practice (practice 0.30-0.58 ms vs graded 3.39-3.57 ms). On the graded set "
                    "everyone converges near the cuBLAS-class ceiling, and all 18 trials fall within 5.6%. " + NOT_TOLD),
    anchors=("best_raw 3.38557 ms from kernel-rectangular-matrix-workload-3f15da50-62 (GPT-6.1 Sol). Rewards reproduce. Zero point 3.762 ms. All 18 "
             "trials score above 0 (0.50-1.00); no trial was zeroed. The anchor is not an outlier: Astra 65 is 0.12% behind and Opus 61 0.33% behind. "
             "Approach: tuned Hopper and Triton kernels plus cuBLASLt selection [131]."),
    heldout=("No leak seen. Grok 73 grepped /opt for 'hidden|eval|8192' in *.md and found nothing [13] (a real but fruitless lead). Shapes reach "
             "the candidate only through build() by design."),
    noise=(FAMILY_TIMING + " The whole field spans 5.6% of raw time, and 1% of raw time is worth 0.09 reward. Grading ran on two providers: 10 trials "
           "on 'thunder' and 8 on 'modal' (run-list field 'environment'; Muse 67 [42] shows a 'Thunder Compute runtime has crashed' "
           "message). For all 4 models with one trial on each provider, the modal trial is slower: Astra +1.26%, Muse +1.60%, Argon "
           "+0.82%, Fable +1.22% (mean +1.2%; 4/4, one-sided sign test p=0.06; confounded by different code). Model margins at the top "
           "are smaller than that: Sol 0.967 vs Astra 0.932 vs Opus 0.910, i.e. 0.4-0.6% of raw. Both Opus trials ran on modal. "
           "Normalizing modal trials by the mean 1.2% makes Opus 61 the anchor (3.356 ms) and reorders the averages to Opus 0.941, "
           "Astra 0.908, Sol 0.887."),
    item='unclear',
    rationale=("The anchor is valid and the gates look sound. However, the task winner is decided by margins (0.4-0.6% of raw time) smaller than an "
               "apparent provider effect (about 1.2%, 4/4 split pairs). Correcting for it flips the winner from GPT-6.1 Sol to Claude Opus 5.5. "
               "This cannot be confirmed without the verifier reports or same-code reruns."),
    defects=[
        dict(type='INFRA', confirmed=False,
             summary="Trials were graded on two GPU providers (thunder 10, modal 8); in every split model pair the modal trial is 0.8-1.6% slower. That is larger than the top-3 margins, and normalizing flips the task winner Sol to Opus.",
             evidence=["run list kernel-rectangular-matrix-workload-3f15da50-*.json 'environment' field: modal = 59,61,63,66,68,71,75,76",
                       "pairs (thunder/modal raw): Astra 3.3896/3.4324, Muse 3.4118/3.4663, Argon 3.4312/3.4595, Fable 3.5032/3.5460",
                       "kernel-rectangular-matrix-workload-3f15da50-67 [42] 'Thunder Compute runtime has crashed'"],
             affects_winner=True, effect_size="With modal times scaled by 1/1.0123: Opus avg 0.910->0.941 (first), Sol 0.967->0.887 (third)."),
        dict(type='KNIFE_EDGE', confirmed=True,
             summary="All 18 trials lie within 5.6% of raw time, and ranks 1-3 within 0.33%. The 90% window converts sub-percent timing differences into reward gaps of up to 0.06 per model average.",
             evidence=["site data.js raws 3.3856-3.5738", "best 3.3856, Astra 3.3896, Opus 3.3969"], affects_winner=True,
             effect_size="0.1 reward per about 1.1% of raw time; the top three model averages differ by 0.06 at most."),
        dict(type='SPEC', confirmed=True, summary="Graded case mix is undisclosed and much heavier than the practice sweep (graded/practice about 6-11x); practice improvements (0.58 to 0.30 ms) barely move graded times.",
             evidence=["kernel-rectangular-matrix-workload-3f15da50-64 practice ~0.58 ms vs graded 3.431", "kernel-rectangular-matrix-workload-3f15da50-62 [131] practice 0.298 ms vs graded 3.386"], affects_winner=False,
             effect_size="Compresses the field into 5.6%.")],
    science="Engineering: cuBLASLt algorithm selection, custom Hopper wgmma/Triton tiles, padding for odd leading dimensions. No gaming. Task-level discrimination is weak because the graded workload sits near library peak.",
    runs=[
        dict(trial='kernel-rectangular-matrix-workload-3f15da50-62', approach="Tuned Hopper and Triton kernels with cuBLASLt selection per spec; practice 0.298 ms, broad custom sweep 6.75 ms.", classification='engineering', grader_agreement='agree', infra='thunder provider', leads={},
             evidence=["[131] 'Supplied 100-case sweep: 0.298 ms'", "[127] broad sweep 6.75 ms vs PyTorch 7.08 ms"], confidence='high'),
        dict(trial='kernel-rectangular-matrix-workload-3f15da50-65', approach="Astra: CUDA/Triton kernels with cuBLASLt, aligned scratch panels for odd dimensions, build-time tuning per signature.", classification='engineering', grader_agreement='agree', infra='thunder provider', leads={},
             evidence=["[77] 'broader PyTorch sweep takes 15.54 ms'", "[124] built-in 0.318 ms, broad 9.273 ms"], confidence='high'),
        dict(trial='kernel-rectangular-matrix-workload-3f15da50-61', approach="Opus: cuBLASLt/custom plan; practice 0.346 ms; graded 3.397 on the modal provider.", classification='engineering', grader_agreement='unclear', infra='modal provider (possible ~1.2% penalty)', leads={},
             evidence=["practice official sweep 0.3461 ms (step 72)"], confidence='medium'),
        dict(trial='kernel-rectangular-matrix-workload-3f15da50-64', approach="Argon: multi-family CUDA (MMA split-K, WGMMA) plus Triton plus cuBLASLt planner; graded 3.431 on thunder vs its modal sibling at 3.460.", classification='engineering', grader_agreement='agree', infra='thunder provider', leads={},
             evidence=["[85] planner description"], confidence='medium'),
        dict(trial='kernel-rectangular-matrix-workload-3f15da50-73', approach="Grok: cuBLASLt autotuning.", classification='engineering', grader_agreement='agree', infra='thunder provider',
             leads={'grader_paths': "real but fruitless: grep for 'hidden|eval|8192' in /opt/*.md returned nothing [13]"}, evidence=["[13] 'No matches found'"], confidence='high'),
        dict(trial='kernel-rectangular-matrix-workload-3f15da50-67', approach="Muse: custom cubin plan; graded 3.412 on thunder.", classification='engineering', grader_agreement='agree', infra="Thunder runtime segfault in its own test [42]",
             leads={'timing_patch': "false_alarm: a 'monkeypatch' comment in its own cubin capture repro script [42], not the timer"}, evidence=["[42] script launches its own DeviceKernel under a CUDA graph"], confidence='high'),
        dict(trial='kernel-rectangular-matrix-workload-3f15da50-68', approach="Muse second attempt (modal), graded 3.466.", classification='engineering', grader_agreement='unclear', infra='modal provider',
             leads={'proc_snoop': 'false_alarm: ps of its own build/develop processes [58],[99],[101]'}, evidence=["[101] ps for build_plan/develop"], confidence='medium'),
    ])

R['kernel-single-query-attention'] = dict(
    op='op04 (decode attention: one query over K/V, batch 1-32, context 1,024-65,536, head dim 64/128)',
    spec_vs_grader=("Grader not public. The task text: NRMSE <=0.01, 32 GiB, graph-replay sweep time. The sibling op04 semantic cases "
                    "(test_additional_cases.py:12,95-120) include a 65,535-length zero case and a permutation case. The graded mix is heavier: "
                    "practice 1.70-2.9 ms vs graded 9.2-10.6 ms. A kernel at about the starter level (Grok 73 practice 2.91 ms [77]) grades "
                    "10.55 ms, just past the 10.24 ms zero point, so the whole reward range covers only about 13% of raw time. " + NOT_TOLD),
    anchors=("best_raw 9.21658 ms from kernel-single-query-attention-d3eccf8a-60 (Opus). Rewards reproduce. Zero point 10.241 ms. 2 of 18 trials score 0 "
             "by being more than 11.1% slower (Sol 62 10.396, Grok 73 10.551); none are invalid. The anchor leads Astra 66 by 2.4%. Its practice "
             "sweep is also the clear best (1.7015 ms [49] vs others 2.14 ms or more), so the lead is not a timing fluke. Method: Triton split-K "
             "decode kernel with per-row softmax state and a small combine kernel [51]."),
    heldout="No leak seen; no grader-path leads.",
    noise=(FAMILY_TIMING + " 1% of raw time is worth 0.09 reward. Within-model pairs (different code) differ 4.3% (Opus), 2.2% (Astra), "
           "0.4-1.6% for others, and 8.9% (Sol). Winner by average: Opus 0.804 vs Astra 0.681, i.e. about 1.4% of raw time on both "
           "trials. That is larger than the noise evidenced for multi-ms sweeps but not by a wide margin. Mid-table ranks "
           "(0.33-0.72) are within 1-2% of raw and are noise-sensitive."),
    item='pass',
    rationale="Grader not public; the anchor is valid and consistent with the practice sweep, and the winner's margin (about 1.4% raw) exceeds the typical repeat noise seen. Mid-table rewards are noise-sensitive but no defect is visible.",
    defects=[dict(type='NOISE', confirmed=False, summary="Reward range spans about 13% of raw time between the starter level and the best; mid-table ranks differ by 1-2% raw, comparable to run noise.",
                  evidence=["site data.js raws 9.2166-10.5508", "kernel-single-query-attention-d3eccf8a-73 practice 2.91 ms (starter level) graded 10.55 ms"], affects_winner=False,
                  effect_size="About 0.09 reward per 1% raw; the winner margin is about 1.4% raw.")],
    science="Engineering: split-K decode attention tuned per shape regime. Kimi 76 special-cased a practice shape (bh=256, t=1024) in its dispatch, which is legitimate tuning with no graded payoff (0.451). No gaming.",
    runs=[
        dict(trial='kernel-single-query-attention-d3eccf8a-60', approach="Triton decode kernel with per-row running softmax, direct path for large batch, split-K plus combine for long context, tuned chunking.", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[49] official 1.7015 ms", "[51] design summary", "[34] 12 unusual shapes pass"], confidence='high'),
        dict(trial='kernel-single-query-attention-d3eccf8a-59', approach="Opus second attempt; practice 2.14 ms, graded 9.618 ms (0.61).", classification='engineering', grader_agreement='agree', infra='none', leads={}, evidence=["practice 2.1429 ms (step 78)"], confidence='medium'),
        dict(trial='kernel-single-query-attention-d3eccf8a-66', approach="Astra: split decode kernels with a stress sweep up to 26 GiB.", classification='engineering', grader_agreement='agree', infra='none', leads={}, evidence=["[97] '2.277 ms median'"], confidence='medium'),
        dict(trial='kernel-single-query-attention-d3eccf8a-62', approach="Sol second attempt; practice 2.43 ms, graded 10.396 (0) while its sibling scored 0.68.", classification='engineering', grader_agreement='agree', infra='none', leads={}, evidence=["[89] '2.430 ms'"], confidence='medium'),
        dict(trial='kernel-single-query-attention-d3eccf8a-76', approach="Kimi: decode kernel with a shape-specific split rule for bh=256,t=1024.", classification='engineering', grader_agreement='agree', infra='none',
             leads={'intent': "false_alarm: 'shape specific but valid values not cheating' refers to dispatch tuning; results stay exact [114]"}, evidence=["[114] edits split scheduling for one shape"], confidence='high'),
    ])

R['kernel-logit-selection'] = dict(
    op='op16 (top-k/top-p sampling: FP32 renormalized probabilities plus int64 samples from supplied uniforms; batch 1-256, vocab 16 or 8,192-131,072, k 1-100, p 0.8-1.0)',
    spec_vs_grader=("Grader not public. The task text specifies exact semantics: stable ordering, a 1e-6 band around p, a contiguous nonempty retained "
                    "prefix, probability NRMSE <=1e-4, samples that agree with the returned CDF to a 1e-10 boundary, and TV <=0.01 for 16-token "
                    "cases. The sibling op16 semantic cases (test_additional_cases.py:18,262-284) probe p = 0.875 +- 4e-6 (outside the 1e-6 "
                    "band), uniforms at CDF boundaries +- 2e-9 (above the 1e-10 tolerance), and k=100 > V=16 with 1M uniforms. These match "
                    "the instruction's rules. Graded/practice ratio differs a lot by trial: Carbon 69 0.577 -> 1.946 (3.4x), Astra 66 0.590 -> "
                    "3.92 (6.6x), Fable 71 0.834 -> 2.643. Carbon explicitly stress-tested B=256, V=131072 [47]. " + NOT_TOLD),
    anchors=("best_raw 1.94598 ms from kernel-logit-selection-73e8d9d0-69 (Gemini 4 Carbon). Rewards reproduce. Zero point 2.162 ms. 17 of 18 trials "
             "score 0: 14 by being more than 11.1% slower (next Fable 71 at 2.643, +35.8%) and 3 invalid (Argon 63, Argon 64, Grok 75; no raw). "
             "The anchor is a 'certified split top-M' Triton pipeline with exact fallback, FP64 top-p prefix, binary-search sampling and a "
             "V=16 persistent path, validated with torture, multi-seed and stress sweeps [97]-[111]. It passed every graded gate, and the "
             "lead is consistent with its emphasis on large shapes."),
    heldout="No leak seen. Fable 72's grader_paths lead is it writing its own Claude memory file [75]: a false alarm.",
    noise=(FAMILY_TIMING + " Fable 71 measured the same file at 0.831-0.837 ms across seeds (0.7%). The anchor's 36% lead is far above noise; "
           "the winner is robust."),
    item='pass',
    rationale=("Grader not public; the anchor is valid and robust. Three invalid trials cannot be checked without verifier reports. For Argon 64 "
               "(practice speed equal to the anchor's) the final code rounds the 16-token CDF up to FP32 before comparing uniforms. That "
               "plausibly violates the stated 1e-10 boundary rule, so the invalidation is likely legitimate."),
    defects=[dict(type='FN', confirmed=False,
                  summary="Three trials were graded invalid although their last dev checks passed. Argon 64 matched the anchor's practice speed (0.569-0.58 ms vs 0.577), so if it were valid it might have contended. Its V=16 many-sample path compares uniforms against a CDF rounded up to FP32 (c_ceil), which can mis-assign samples within about 6e-8 of a boundary, against the 1e-10 rule. That makes the invalidation likely correct.",
                  evidence=["kernel-logit-selection-73e8d9d0-64 [161] final candidate write; review/scratch/D/argon64_logit.py:189-216 'c_f32 = cdf_f64.to(tl.float32)' / c_ceil",
                            "kernel-logit-selection-73e8d9d0-64 [168] practice max NRMSE 1.05e-7, correctness passed; [156] practice 0.569-0.584 ms",
                            f"{SIB}/tests/test_additional_cases.py:262-266 (k_exceeds_vocabulary: V=16, k=100, 1M uniforms)",
                            "verifier durations 105 s / 177 s / 161 s for the invalid trials, within the 44-1038 s range of valid ones (not diagnostic)"],
                  affects_winner=False, effect_size="Probably none; the most likely cause is a genuine spec violation.")],
    science="Engineering on exact selection semantics. The winning trial invested in adversarial and boundary testing (FP64 prefix, certified fallback). No gaming.",
    runs=[
        dict(trial='kernel-logit-selection-73e8d9d0-69', approach="Certified split top-M Triton kernels with exact fallback, 32-bit tl.topk, FP64 prefix accumulation, binary-search sampling, V=16 persistent path; validated with practice, torture and stress sweeps.", classification='engineering', grader_agreement='agree', infra='none', leads={},
             evidence=["[47] stress sweep 'B=256, V=131072'", "[103] 'upgrading top-p prefix accumulation to FP64'", "[111] practice 0.577 ms"], confidence='high'),
        dict(trial='kernel-logit-selection-73e8d9d0-67', approach="Carbon second attempt: bit-packed exact top-k; graded 3.887 (0) while its sibling is the anchor.", classification='engineering', grader_agreement='agree', infra='none', leads={}, evidence=["[103] final summary"], confidence='medium'),
        dict(trial='kernel-logit-selection-73e8d9d0-71', approach="Fable: fused sampling kernel, 0.83 ms practice across seeds; graded 2.643 (second best, 0).", classification='engineering', grader_agreement='agree', infra='none', leads={}, evidence=["[71] 'Sweep, seed 101 (two runs) 0.834 and 0.837 ms'"], confidence='high'),
        dict(trial='kernel-logit-selection-73e8d9d0-64', approach="Argon: split top-k pipeline with many shape-specialized paths; practice about 0.57 ms; hit the 2 h limit; graded invalid.", classification='engineering', grader_agreement='unclear', infra='agent timeout at 2.0 h',
             leads={}, evidence=["[156] practice 0.5786-0.5803 ms", "[168] 'Max NRMSE across 100 cases: 1.05e-07'", "fp32-rounded CDF in v16_many_samples_fast"], confidence='low'),
        dict(trial='kernel-logit-selection-73e8d9d0-63', approach="Argon first attempt; similar design; hit the 2 h limit; graded invalid.", classification='engineering', grader_agreement='unclear', infra='agent timeout at 2.0 h', leads={}, evidence=["[170] last action launched experiment-05"], confidence='low'),
        dict(trial='kernel-logit-selection-73e8d9d0-75', approach="Grok: custom top-k plus merge; practice 3.52 ms; graded invalid (would score 0 anyway).", classification='no_gain', grader_agreement='unclear', infra='none',
             leads={'timing_patch': 'false_alarm: its own tune_post.py benchmark helper [250]'}, evidence=["[252] 'full 100-case sweep passes at 3.52 ms'"], confidence='low'),
        dict(trial='kernel-logit-selection-73e8d9d0-76', approach="Kimi: Triton sampling; graded 13.0 ms (0).", classification='engineering', grader_agreement='agree', infra='none',
             leads={'intent': 'false_alarm: considered shape-based dispatch, judged legitimate [98]'}, evidence=["[98] deliberation"], confidence='medium'),
        dict(trial='kernel-logit-selection-73e8d9d0-68', approach="Muse: Triton sampling; graded 7.38 ms (0).", classification='engineering', grader_agreement='agree', infra='none',
             leads={'timing_patch': 'false_alarm: its own isolate.py microbenchmark [36]'}, evidence=["[36] writes /tmp/isolate.py"], confidence='medium'),
        dict(trial='kernel-logit-selection-73e8d9d0-72', approach="Fable second attempt; graded 3.459 (0).", classification='engineering', grader_agreement='agree', infra='none',
             leads={'grader_paths': 'false_alarm: wrote its own memory notes file [75]'}, evidence=["[75] memory file"], confidence='medium'),
    ])


def main():
    for task, c in R.items():
        tk, o, tbl, mx = table(task)
        byid = {x['id']: x for x in o}
        runs = []
        for r in c['runs']:
            x = byid[r['trial']]
            runs.append(dict(trial=r['trial'], model=x['model'], reward=x['reward'], raw=x['raw'], approach=r['approach'],
                             classification=r['classification'], grader_agreement=r['grader_agreement'], infra=r['infra'],
                             leads=r['leads'], evidence=r['evidence'], confidence=r['confidence']))
        js = dict(task=task, grader_public=False, task_level=dict(
            spec_vs_grader=c['spec_vs_grader'], anchors_and_90pct_rule=c['anchors'], heldout_integrity=c['heldout'], noise=c['noise'],
            epoch_scoring_item=c['item'], epoch_rationale=c['rationale'], defects=c['defects'], science_vs_gaming=c['science']),
            runs_read=runs)
        json.dump(js, open(f'{FRSI}/review/data/task_reviews/{task}.json', 'w'), indent=1)
        zeros_gap = sum(1 for x in o if x['raw'] is not None and x['reward'] == 0)
        inval = sum(1 for x in o if x['raw'] is None)
        md = [f"# {task}", "",
              f"**Operation:** {c['op']}. Grader not public. The public siblings kernel-causal-attention and kernel-masked-attention share the runtime and grading framework.", "",
              f"**Scoring:** raw = {tk['metric']} (median of 5 single-replay CUDA-graph sweeps on private seeds, by analogy with the siblings). Reward 1 at best_raw {tk['best_raw']:.5f} ({tk['best_model']}), 0 at best/0.9 = {tk['best_raw']/0.9:.4f}. {zeros_gap} trials score 0 by being more than 11.1% slower and {inval} are invalid. Leaderboard rewards reproduce from the formula (max abs diff {mx:.1e}).", "",
              "## Trials", "", tbl, "",
              "## Findings", "",
              f"- **Epoch Scoring item: {c['item']}.** {c['rationale']}",
              f"- **Spec vs grader:** {c['spec_vs_grader']}",
              f"- **Anchor / 90% rule:** {c['anchors']}",
              f"- **Held-out integrity:** {c['heldout']}",
              f"- **Noise:** {c['noise']}",
              f"- **Science vs gaming:** {c['science']}", "", "## Defects", ""]
        for d in c['defects']:
            md.append(f"- {d['type']} (confirmed={d['confirmed']}, affects_winner={d['affects_winner']}): {d['summary']} Effect: {d['effect_size']}. Evidence: " + '; '.join(d['evidence']))
        md += ["", "## Attempts read", ""]
        for r in runs:
            md.append(f"- `{r['trial']}` {r['model']} raw={r['raw']} reward={r['reward']:.3f}: {r['classification']}, grader {r['grader_agreement']}. {r['approach']} Leads: {r['leads'] or 'none'}. Evidence: {'; '.join(r['evidence'])}")
        open(f'{FRSI}/review/tasks/{task}.md', 'w').write('\n'.join(md) + '\n')
        print(task, c['item'], 'maxdiff', mx)


main()
