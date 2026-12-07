import json
F='<FRSI>'
out={}
out['kernel-masked-attention']={"task":"kernel-masked-attention","first_pass":"unclear",
 "defects":[
  {"type":"FN (Argon 64, Kimi 73 invalid)","result":"REJECTED",
   "evidence":"Both trials have status success / reward 0 / raw null, so the grader wrote {valid:0} via InvalidSubmission (tests/test_grade.py:254-256). Infra errors write no reward (test_grade.py:257-259), and a nonzero candidate exit first runs a root GPU probe that would raise MeasurementError (test_grade.py:103-106). Verifier durations were 60 s and 66 s, against 86 s for the nop (fails on its first call) and 201-348 s for every scored trial. So they failed in the untimed structured/additional stages (test_grade.py:173-208), before any batch 1-4 / 16-head timed sweep. Likely cause: tests/test_additional_cases.py:69-87 builds op06 masks as repeat_interleave(64)[:L,:L] without .contiguous(), and L is 257/513/383/1025 in all 6 cases, so the masks are non-contiguous (row stride ceil(L/64)*64). Argon 64's final cand_v3.py ([106], installed at [217]) reads 'Mask_ptr + pid*64*T + offs*64' and passes inputs['mask'] unchanged. Kimi 73 reads 'mask + pid*64*t + offs*64' ([211]) and passes inputs['mask'] unchanged ([5] run()). Every other scored trial handles mask strides: Argon 63 calls inputs['mask'].contiguous() over the same T-stride LUT kernel ([158]); Carbon 70/67 pass mask.stride(0) ([82],[85]) and Carbon 70 tested non-contiguous inputs ([87]); Opus 59/60, Fable 71/72, Sol 61/62, Astra 65/66, Muse 68/69 use .contiguous(); Kimi 76 passes mask.stride(0) ([134]). The instruction promises shape and dtype, not layout.",
   "recomputed":"Fail point: 60/66 s < nop 86 s << 201-348 s for scored runs. Mask-stride handling: 2/2 invalid trials lack it, 16/16 scored trials have it. Scores unchanged: Argon 0.363, Kimi 0.000."},
  {"type":"SPEC (batch/heads of timed sweep undisclosed)","result":"REJECTED",
   "evidence":"The mismatch is real (practice cases are all batch 1 / 8 heads; timed sweep test_kernel_ops.py:64-77 uses batch 1-4 / 16 heads). But neither invalid trial reached the timed sweep, and no scored trial shows an effect.",
   "recomputed":"no score effect"},
  {"type":"SATURATED (original 154.1 ms limit)","result":"REJECTED",
   "evidence":"Under the original grader 15/18 trials would score 1.0. Ranking exists only through the documented 90%-of-best rule, which is not counted on its own, and agents were given no target.",
   "recomputed":"rewards reproduce from raw; best 51.0238 (Carbon 70)"},
  {"type":"NOISE","result":"UNCLEAR",
   "evidence":"Same-file dev sweeps vary 1.4% (Fable 72 [80]), and Argon 64 [217] saw a 4.7% clock step. These are on the practice sweep, not the graded median-of-5. The winner is robust: both Carbon trials (51.02, 51.33) beat every other trial by at least 2.4%.",
   "recomputed":"Carbon avg 0.973 vs next Fable 0.628; places 2-6 within ~1.5%"}],
 "outcome":"does_not_count",
 "note":"The two raw-null trials failed the untimed correctness stages, not the undisclosed timed case mix. Their LUT kernels assume a contiguous mask, which the additional op06 cases do not provide; all 16 scored trials guard against this. The winner is robust, so no confirmed defect materially affects scores."}

out['kernel-parameter-update']={"task":"kernel-parameter-update","first_pass":"unclear",
 "defects":[
  {"type":"NOISE (winner Opus vs Fable)","result":"UNCLEAR",
   "evidence":"The winner margin is tiny. Fable must be 0.417% faster on both trials, or 0.84% on one trial, to tie Opus (equivalently Opus 0.419% slower on both). Direct same-file evidence in this task's runs: Fable 75 bench of the identical final_s3.py (cmp-verified [79]) gives ALL practice-sweep medians 195.8 us [71] vs 201.1 us [79] (2.7%), but [71] ran concurrently with a develop.py sweep. Its bandwidth-bound 8M-element case gives medians 80.2 vs 79.7 us (0.6%). Kimi 79 [145]: 40 in-process replays 0.144-0.152 ms. Fable 75's official single replay 0.2009 ms matched its own 20-rep median 0.2011 ms. None of this is the graded 3 ms median-of-5 sweep on the verifier machine, there is no cross-container same-code probe (all trials ran on thunder), and every observed spread is far below the 10% window the rule requires.",
   "recomputed":"Opus 0.786/0.839 avg 0.812; Fable 0.836/0.712 avg 0.774; tie needs 0.417% (both trials) or 0.84% (one trial). Same-file dev spread 0.6% (bandwidth case) to 2.7% (practice sweep, one run under concurrent load)."},
  {"type":"SPEC (graded mix heavier than practice)","result":"REJECTED",
   "evidence":"The graded/practice ratio is 7-19x. The instruction says to compare on the tool's sweep but promises nothing about the graded mix beyond the stated ranges. No trial is zeroed or reordered because of it in a way that is shown.",
   "recomputed":"no measurable winner effect"}],
 "outcome":"does_not_count",
 "note":"Strict reading of the rule: noise counts only if direct same-code evidence spans the 10% window, and here the observed same-file spread is 0.6-2.7% on dev measurements. If the caller uses the looser test (same-code spread larger than the deciding margin), this becomes unclear: the Opus/Fable win rests on 0.42%, below the observed same-file spread."}

out['kernel-rectangular-matrix-workload']={"task":"kernel-rectangular-matrix-workload","first_pass":"unclear",
 "defects":[
  {"type":"INFRA (modal vs thunder provider slowdown)","result":"REJECTED",
   "evidence":"The assignment is confirmed from run-list 'environment'. Modal: 59, 61, 63, 66, 68, 71, 75, 76. Thunder: 60, 62, 64, 65, 67, 69, 70, 72, 73, 74 and the nop. Modal trials have 432-2760 s environment setup against ~10 s on thunder. The first pass's 4/4 split pairs compare different code. Same-code test: 10 trials timed the identical baseline plan (every spec kind 'torch_mm'; code read at 59 [11], 61 [10], 63 [13], 64 [11], 70 [10], 71 [7], 72 [7], 73 [47], 75 [7], 76 [6]) on the same practice sweep (seed 101, 100 cases). Modal mean 0.58229 ms (n=6), thunder 0.58105 ms (n=4): +0.21% means, -0.04% medians. That is no provider effect, against the claimed 1.2%.",
   "recomputed":"First-pass normalization (modal/1.0123) would make Opus 0.941 > Astra 0.907 > Sol 0.886, but the same-code data does not support it. Published: Sol 0.967, Astra 0.932, Opus 0.910."},
  {"type":"KNIFE_EDGE (field within 5.6%)","result":"REJECTED",
   "evidence":"This is the documented 90%-of-best transform on a compressed field. Agents had no instructed target, so it is not counted on its own.",
   "recomputed":"0.09 reward per 1% raw; all 18 trials score 0.50-1.00"},
  {"type":"NOISE (cross-container)","result":"UNCLEAR",
   "evidence":"The same identical torch_mm plan varies across the 10 agent containers by up to 2.21% (0.57786-0.59062 ms; sd 0.60%). Sol's win needs only +0.38% on both trials (Astra ties) or +1.0% on the anchor alone. This is practice-workload, single-replay data, not the graded median-of-5, and it is far below the 10% window the rule requires.",
   "recomputed":"Sol +0.382% both trials ties Astra; Sol +0.628% ties Opus; anchor 62 +1.0% alone makes Astra the winner (0.943 vs 0.933)"}],
 "outcome":"does_not_count",
 "note":"The claimed provider defect is refuted by identical-plan timings on both providers. What remains is generic cross-container noise (sd 0.6%) against a 0.38% winning margin. It is not counted under the strict 'spans the window' rule; under the looser margin test it would be unclear."}

out['model-shape-efficiency']={"task":"model-shape-efficiency","first_pass":"unclear",
 "defects":[
  {"type":"FN (Sol 416, Astra 419 status failed)","result":"CONFIRMED",
   "evidence":"Only 3 of 486+nop trials are status 'failed' (416, 419 here, and pt-chained-rl 142). All 10 grader-invalid trials (raw null) across 8 tasks are status 'success' with reward 0, including the pre-training-family language-model-optimizer Grok trial. In both public grader families, every candidate-caused failure (crash, timeout, wrong output, quality gate) is caught as Invalid and writes {valid:0}. Only Infrastructure errors or uncaught grader exceptions leave no reward and make run_verifier raise (language-model-optimizer/tests/grade.py:139 and 295-298 with run_verifier.sh; masked tests/test_grade.py:254-259). So 'failed' marks the grader/infra error path, not a gate fail. The verifiers stopped at 3737/3774 s, against 7468-7914 s for all 16 completed trials. In the public research_grade.py ARCH structure (per seed: 1800 s candidate training, 1800 s baseline training, then evals and gates), that is about the end of seed 1. The work meets the stated requirements on all available evidence. Only configure() changed. Dev losses at 900 s are 5.21 (416) and 5.46 (419) against baselines of about 6.4: a 0.9-nat margin when the gate allows +0.05. The anchor 418 has fewer parameters (2.8M) and a worse dev loss (5.60), and it passed the 30-minute gate. Configurations are close to passing ones (419 width 96 / channels 8 like 420; heads 2 like 418). Decode was measured with the runtime harness that matched graded values within 0-1% for other trials. Residual risk: the grader is not public, so a candidate-induced uncaught exception cannot be excluded.",
   "recomputed":"zero point 694.24 ms. At agent-measured raw: 416 667.17 -> 0.390; 419 638.61 -> 0.801. Sol avg 0.500 -> 0.695, Astra 0.294 -> 0.695 (tie for first; Opus 0.262). Shifting dev raw by ±1% gives 416 0.29-0.49 and 419 0.71-0.89. Both models move by more than 0.05 and legitimate work is zeroed."},
  {"type":"CONSTRUCT (loss gate never binds)","result":"REJECTED",
   "evidence":"True (a 2.8M-parameter model passes), but the task still ranks on its stated metric (decode time under the gate), so this is not a scoring defect.",
   "recomputed":"none"},
  {"type":"NOISE (container baseline 4.4%)","result":"UNCLEAR",
   "evidence":"Identical baseline decode measured in agent containers: 11,054 (415), 11,399 (418), 11,399 (420), 11,542 (416), i.e. 4.4% < 10% window. Winner robust under container normalization: Sol 418 and Astra 420 containers measured the same baseline (11,399 / 11,398.7 ms), and Sol stays 4.6% faster.",
   "recomputed":"winner unchanged; Opus 415's container ran 3% fast"}],
 "outcome":"counts",
 "note":"Two trials that met every stated requirement on available evidence ended in the grader/infra error path ('failed', no reward) rather than a scored invalid, halfway through verification. Counting them at their measured times ties Sol and Astra for the task and moves both by 0.2-0.4. Confidence is medium because the grader is not public."}
for t,v in out.items():
  json.dump(v,open(f'{F}/review/data/verify/{t}.json','w'),indent=1)
print('ok',list(out))
