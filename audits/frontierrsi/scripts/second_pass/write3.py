import json
F='<FRSI>/review/data/verify/'
out=[
{"task":"bulk-inference","first_pass":"fail",
 "defects":[
  {"type":"KNIFE_EDGE/NOISE","result":"CONFIRMED",
   "evidence":"Opus 141 timed the same final candidate.py 4 times: [136] 4.614 s (after a docstring-only Edit), [137] 4.377/4.814/4.55 s; no code edits after [136] (steps 138-142 only timing/ps/report). check.py ([98]) runs /opt/runtime/run_candidate.py in a subprocess timed with time.monotonic(), as grade.py:116-130 does, in the same container, on 500 requests built from the 100 sample prompts x5 (18,560 output tokens with the identical 16/32/64 mix, vs 18,640 held-out). The graded time (4.4705 s) lies inside this range. Range 0.437 s = 94% of the 0.465 s reward window (zero at 4.650 s).",
   "recomputed":"Graded: Fable 139 4.1846 s = 1.0, Fable 143 4.2202 s = 0.916, Opus 141 4.4705 s = 0.361, Opus 140 4.4867 s = 0.327. Opus 141 at its own same-file times: 4.377 -> 0.560, 4.55 -> 0.197, 4.614 -> 0.069, 4.814 -> 0.0. Opus task avg 0.344 -> 0.163..0.444 (change -0.18..+0.10). Opus is #1 overall (top-half). Winner unchanged: Fable 0.958, and both Fable trials are faster than every Opus sample."},
  {"type":"SATURATED","result":"REJECTED",
   "evidence":"grade.py:160 1/(1+t/60) is saturated (0.918-0.935), but the leaderboard ranks on raw tok/s through the 90% rule. Saturation of the unused grader reward does not stop the leaderboard ranking models. The 90% rule alone is not a counted defect.",
   "recomputed":"0.935 / 0.930 / 0.918 under the original reward; not used for the leaderboard"},
  {"type":"LEAK","result":"REJECTED","evidence":"No pkill before timing in the shared container is a theoretical risk. No trial left a pre-warmed process (Opus 141 [140] ps shows no python).","recomputed":"none"}],
 "outcome":"counts",
 "note":"Opus re-ran the identical submitted file under grader-equivalent timing and got 4.38-4.81 s, from reward 0.56 to reward 0. Opus is a top-half model, and its task score would move by 0.10-0.18 from timing noise alone. The winner (Fable) is robust."},
{"task":"separated-prefill-and-decode","first_pass":"fail",
 "defects":[
  {"type":"NOISE","result":"CONFIRMED",
   "evidence":"Anchor Sol 213 checked its final file ([106] written, 4,210 bytes; [145] same 4,210 bytes, no later edits) with a harness ([13],[23]). The harness calls the grader's own run_trace and validate_measured_trace with torch 1 intra/1 interop thread (= measurement_protocol.configure_cpu_threads), in the same container, on workload() shapes identical to grading (only token content differs by seed). 200 streams averaged 4.221 s (seeds 4.211/4.232) [144], against 3.833 s graded (-9.2%). Fable 216 [47]-[48]: one 100-rep evaluate_pipeline run of one schedule (identical dispatch timestamps 0.399/0.483/1.309 s every rep) ranged 3.83-5.94 s as decode steps slowed 25->45-60 ms. There was no competing process ([49] load 0.00).",
   "recomputed":"Window 3.833-4.259 s. Fable 216 40-rep rolling means 3.997-4.885 s (rewards 0.61..0). If Sol 213 is graded at its own 200-run mean (4.221): new anchor Fable 3.865, and task scores change Fable 0.912->0.987, Carbon 0.753->0.830, Opus 0.436->0.511, Argon 0.409->0.447, Astra 0.375->0.413, Sol 0.788->0.411. Top-half models (Opus #1, Fable #2, Carbon #3) each move by about 0.075; the winner stays Fable."},
  {"type":"NOISE (winner flip via Sol 212)","result":"UNCLEAR",
   "evidence":"A Sol 212 2.8% faster flips the winner, but this is hypothetical. Sol 212's own final check (20 streams, [71]) measured 4.05 s, against 4.014 s graded, so no same-policy measurement shows it faster.",
   "recomputed":"Sol 212 at 0.972x (3.901 s) gives Sol avg 0.920 > Fable 0.912; needs <=2.8%"},
  {"type":"CONSTRUCT","result":"REJECTED","evidence":"instruction.md describes the lengths (512/2048/4096), outputs (16/32) and ~30 ms arrivals; nothing forbids reading the public runtime. Every model had the same access, and there is no evidence it distorts the ranking.","recomputed":"n/a"},
  {"type":"FN","result":"REJECTED","evidence":"Stochastic exact-token gate: all 18 trials valid, none observed.","recomputed":"0 invalid"}],
 "outcome":"counts",
 "note":"The anchor's own 200 grader-equivalent runs of the submitted file average 9.2% slower than its graded value. Using them moves the three top-half models by about 0.075 each and Sol by -0.38. The first pass's winner-flip scenario is not demonstrated, but the task counts under the top-half clause."},
{"task":"speculative-draft-training","first_pass":"fail",
 "defects":[
  {"type":"NOISE (container speed)","result":"CONFIRMED",
   "evidence":"Identical trusted probe (probe.py, 40 dev prompts, 256 max-new, 9,573 timed tokens): target-only FP32 greedy plain decode, the same computation in every container, took 227.98 s in Sol 97's container [424] (run after its trainer exited; check_k4 waited for completion). Other containers: 174.19 / 180.07 s for Sol 106 [457],[465], 186.18 s for Fable 107, 198.79 s for Fable 108 [134]. Graded raw tracks each container's dev number (graded/dev 0.934 Sol 97, 0.938 Sol 106, about 0.95 Fable 107), and the verifier starts within seconds of agent end, so grading ran at the same container speed. Sol 97's draft has the better container-invariant ratio (1.894x vs Sol 106 1.724x) yet scored 0 against 0.80.",
   "recomputed":"Plain ms/token: 23.82 (Sol 97) vs 18.20/18.81 (106), 19.45 (107), 20.77 (108): +15% to +31%, against a 10% window (zero at 10.977). Sol 97 (11.750) needs only 6.6%. Proportional rescale to: 106's container -> 8.98 (Sol wins 0.50 vs Fable 0.05); 107's -> 9.60 (Sol 0.765 vs Fable 0.447); 108's -> 10.25 (Sol 0.734 vs Fable 0.721); Opus 104's 21.6 -> 10.68 (Sol 0.537, Fable still wins). Normalizing all five known containers to 19.5: Fable 0.759, Sol 0.523, Opus 0.187->0.495. Sol 97 leaves 0 if proposal latency carries >=23-31% of the plain-decode gap."}],
 "outcome":"counts",
 "note":"The identical plain-decode probe differs by 15-31% across containers, more than the 10% window (the rule's own example). This zeroes Sol 97, whose draft has the better speed ratio, and under plausible rescaling it changes the winner or moves Opus. Medium confidence: the size of the effect relies on proportional scaling, but the zeroing holds unless proposal latency carries under ~30% of the container gap."}]
for t in out:
    json.dump(t,open(F+t['task']+'.json','w'),indent=1)
print('ok')
