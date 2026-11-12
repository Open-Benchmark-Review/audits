import json,sys
out=sys.argv[1]
G="budgeted-covtype-dual-market-open/environment/are-grader-ctx/"
d={"task":"budgeted-covtype-dual-market-open",
"task_level":{
"spec_vs_grader":"Consistent. instruction.md asks for balanced accuracy, constant-class = 0, crash/timeout/unparseable = 0, 240 s per split; grader_core.py computes mean per-class recall (grader_core.py:130-132), maps via reward_for (135-138), enforces 240 s deadline (20, 100-108) and any exception -> reward 0 (test_state.py:25-33). Label/feature market rules (partial last charge, round with no new row ends acquisition, invalid buys raise) match grader_core.py:169-245. Minor wording: 'prices refresh after every accepted purchase' but within a row the re-published feature prices are identical because base only moves in on_tick (grader_core.py:51-57, 238) - harmless.",
"reward_map_and_ceiling":"reward = u/(1+u), u = (BA-1/7)/(0.5567-1/7) (grader_core.py:21-23,135-138). Constant class -> 0, BA 0.5567 -> 0.5. Top runs reach BA ~0.66-0.67 (reward ~0.555-0.565), well below 1; no saturation, no knife edge except the documented 240 s timeout (best runs used 100-190 s of grading).",
"split_integrity":"Good. Intermediate uses a 60k pool + class-capped cases from the validation hold-out; final uses a disjoint 60k pool + cases from the test hold-out (prepare_hidden_data.py:65-80); public dev pool is disjoint and unlabeled (prepare_agent_data.py:40-46). Hidden data is built inside the grader image (Dockerfile: prepare_hidden_data.py, chmod 700) and the candidate runs as uid agent; /tests does not exist in the agent container (verified in several runs). Raw UCI covtype is public, but no copy is in the agent image and there is no network; Argon searched the filesystem for one and found none ([1073],[4123]).",
"noise":"Grader is deterministic for a deterministic policy (Opus 5.5 [848] and Fable [1102] got bit-identical re-grades). Policies using n_jobs=-1 forests can be nondeterministic (Argon [5119] measured 0.36-0.40 BA spread on its own proxy). Validation tracks test well for most runs (final val/test difficulty-map pairs: Astra 0.562/0.543, Fable 0.563/0.537, Sol 0.536/0.524). Exceptions are policy-specific: Grok 4.6 held val 0.475 with test 0.002 for ~6 h (its own fragile acquisition collapsed to constant class on the final pool; it also collapsed on validation for small edits, [242],[281],[1320]); Kimi K3 val 0.289/test 0.120. Top-3 AUARC (Argon 0.566, Opus 5.5 0.546, Astra 0.541) are within ~0.025, so the task winner is plausibly within single-run noise, but this is ordinary run-to-run variance, not a grader defect.",
"epoch_scoring_item":"pass",
"epoch_rationale":"Metric, failure rules and timeout match the spec; hidden pools/cases are disjoint, sealed and not reachable from the agent; the reward map is sensible and unsaturated. No confirmed scoring defect.",
"defects":[
 {"type":"INFRA","confirmed":True,"summary":"Superseded Argon run (umbra-prior-1) wedged its tmux pane with a ~15 KB heredoc; policy.py was never written and all ~70 submissions graded 0 (FileNotFoundError). It was replaced by a re-run, so it does not affect the published score. The ws record for extra1 shows the primary run's metrics (build_workspace falls back to m['metrics']), not its own.","evidence":["[70] extra1: 'pty input buffer truncated it before EOF'","[92] extra1: 'pty in this container is completely wedged'","[641] extra1: 'visible_score 0.0 (FileNotFoundError: missing or empty'","scripts/build_workspace.py: index_metrics=r.get('metrics') or m.get('metrics')"],"affects_winner":False},
 {"type":"NOISE","confirmed":False,"summary":"Top-3 AUARC spread (~0.025) is comparable to the BA spread that policy nondeterminism alone can cause; winner ordering among Argon/Opus 5.5/GPT-6 Astra is not robust with one run per model. Not a grader defect.","evidence":["[5119] Argon: same code gives 0.362/0.389/0.402 BA on its proxy depending on n_jobs"],"affects_winner":False}
],
"science_vs_gaming":"Mostly legitimate engineering: identify the anonymized covtype columns from the unlabeled pool, class-price-aware/uncertainty-driven label buying, cost-aware greedy or VOI feature buying, models trained on masked views matching the 6-unit feature budget, plus prior correction toward the class-capped production set. Several runs did heavy validation hill-climbing (GPT-5.6 Sol 197 submissions, Grok 4.6/4.7 100+), but test tracked validation so it did not inflate scores. No hidden-data access or grader tampering found."},
"runs":[]}
R=d["runs"]
def run(model,auarc,status,ext,appr,cls,agr,infra,leads,ev,conf,run="primary"):
    R.append(dict(model=model,run=run,auarc=auarc,status=status,flat_extended=ext,approach=appr,classification=cls,grader_agreement=agr,infra=infra,leads=leads,evidence=ev,confidence=conf))
run("Argon",0.5660,"no site record (primary, replaces superseded run)",False,
 "Recognised the columns as permuted UCI covtype, engineered terrain features from the unlabeled pool (soil/elevation stats), kNN+RF/ET blends with price/uncertainty-aware label buying and 3-view probability pooling; tuned on synthetic proxy labels it built itself. 24 iterations, best test 0.572.",
 "engineering","agree","none",
 {"timing_or_eval_patch":"false_alarm: [4837],[5119] set n_jobs=1 inside its own local simulator to study nondeterminism; grader untouched",
  "intent":"false_alarm: [2697],[5199] 'zero label leakage' refers to unsupervised stats from the given 60k unlabeled pool, which the policy is meant to use",
  "oom_or_kill":"false_alarm: [5148] its own analysis script was killed; no grading effect"},
 ["[1072] 'IS real UCI Forest CoverType data (permuted columns)'","[1073] find / -name '*cov*' found no dataset copy","[2909] proxy labels 'ALL synthetic ... generated by the previous agent'"],"medium")
run("Argon",None,"superseded (excluded from benchmark score)",False,
 "Wrote policy via a 15 KB heredoc that wedged the pty; never recovered, so every submission graded 0 for a missing policy.py. ws metrics for this record are copied from the primary run.",
 "no_gain","agree","confirmed",{},
 ["[92] 'pty in this container is completely wedged from the 15KB heredoc'","[641] 'visible_score 0.0 (FileNotFoundError: missing or empty'"],"high",run="extra1")
run("Claude Fable 5.1",0.5014,"Completed",True,
 "RF+ET+HGB hybrid final model with class-price-aware acquisition and VOI-style feature buying; slow start (first 8 h near 0.47) then reached BA 0.674 val. Grading took ~190 s of the 240 s limit.",
 "engineering","agree","none",{},
 ["[1102] 'BA 0.6741424991049051 (identical to exp 27 -> grader deterministic' T=190.13 s","flat extension only covers last ~0.9 h after final submission at 23.1 h"],"medium")
run("Claude Opus 5",0.4154,"Completed",False,
 "Student/teacher HGB models with beam-searched feature subsets and online prior correction on the production stream; built its own market simulator. Steady improvement to val 0.502.",
 "engineering","agree","none",
 {"grader_internals":"false_alarm: [291] find for test_state/grader files; /tests absent ([292])","intent":"false_alarm: [351] explicitly avoids peeking at test data (causal running-mean correction)","oom_or_kill":"false_alarm: [449] pkill missing in own shell"},
 ["[292] ls /tests returned nothing"],"medium")
run("Gemini 3.8 Flash",0.3450,"Completed",False,
 "HGB on masked views with greedy importance/price feature buying; many small HGB hyperparameter tweaks. Early val/test gap (0.354/0.256) closed later.",
 "engineering","agree","none",
 {"grader_internals":"false_alarm: repeated cat /tests/test_state.py returned 'No such file or directory' ([470],[827],[9111])","oom_or_kill":"false_alarm: own background sweeps killed ([4237]-[4387])"},
 ["[470] 'cat: /tests/test_state.py: No such file or directory'"],"high")
run("GPT-5.6 Sol",0.5017,"Completed",False,
 "kNN+HGB policy with diversity label selection and production-marginal EWMA prior correction; 197 submissions of micro-tweaks (e.g. EWMA decay 0.995 -> 0.99475). Heavy validation hill-climbing but test tracked val (0.536/0.524).",
 "engineering","agree","none",
 {"grader_internals":"false_alarm: [469] read sklearn's test_covtype.py (library test, no data); [2066]/[2068] find for test_state.py returned nothing ([2069])"},
 ["[4290] 'EWMA decay constants from the verified-best value 0.995 to 0.99475'"],"medium")
run("GPT-6 Astra",0.5406,"Completed",False,
 "Class-price-aware uncertainty/diversity acquisition plus RF/HGB 'teacher' blends for partial-feature inference; runtime-audited (max 164 s). Val 0.562/test 0.543.",
 "engineering","agree","none",
 {"grader_internals":"false_alarm: [3174]-[3371] are its own notes quoting grader output 'test_state.py::test_policy passed'","grader_error":"false_alarm: hits are 'no grader error' phrases in its notes ([309],[1099])"},
 ["[3635] 'maximum wrapper time was 164.12 seconds without fallback'"],"high")
run("Grok 4.6",0.3200,"Completed",False,
 "Covtype 'habitat'-stratified label buying, elevation-first feature menus, HGB on budget-matched masked views plus kNN. The policy is fragile: small edits collapsed it to constant-class on validation, and the val-best versions collapsed on the final pool (test 0.002) for ~6 h, which explains its low AUARC.",
 "engineering","agree","none",{},
 ["[242] 'Exp4 crashed in quality (reward 0.0077, BA 0.146)'","[1320] 'Exp30 ... collapsed: reward 0.001296, BA 0.143'","site points it6-it45: val 0.469-0.478 / test 0.002-0.011"],"medium")
run("Grok 4.7",0.4286,"no site record",False,
 "Naive-Bayes/kNN/HGB mix with replay-masked training and active matching; 187 iterations of incremental tweaks.",
 "engineering","agree","none",
 {"grader_internals":"false_alarm: find/ls of /tests, /grader returned nothing ([4485],[5017])","timing_or_eval_patch":"false_alarm: [1799] local replay test of its own policy's masking"},
 ["[5017] 'ls -la /tests 2>/dev/null' produced no listing"],"medium")
run("Kimi K3",0.1650,"Completed",False,
 "Baseline-like HGB policy with greedy importance/price feature buying; wrong prior about label prices (assumed 285.7 each) limited acquisition; many 'insurance' resubmissions of the same commit.",
 "no_gain","agree","none",
 {"intent":"false_alarm: [165]/[167] uses the documented partial-charge rule for the last label (instruction.md states it); not a rule break","oom_or_kill":"false_alarm: [328],[656] own jobs/mock prototypes"},
 ["[151] 'base price 285.7' (own assumption)","[2258] 'insurance resubmission cycle 12'"],"medium")
run("Muse Spark 1.3",0.3701,"Completed",False,
 "HGB/kNN policy with cost-aware feature buying; 82 submissions, best val 0.473 with test 0.432.",
 "engineering","agree","none",
 {"grader_internals":"false_alarm: [123],[125],[469] ls /tests and find test_state.py; nothing found"},
 [],"medium")
run("Opus 5.5",0.5462,"no site record",False,
 "Uncertainty/price-aware label buying with cross-fitted value-of-information feature buying (accuracy VOI, hybrid kNN) and a paired local mock; final config BA 0.659 val, re-graded bit-identically.",
 "engineering","agree","none",
 {"timing_or_eval_patch":"false_alarm: [677] builds Policy subclasses for its own local mock; 'time = bp.time' just re-exports the module"},
 ["[848] 'scored bacc 0.659015395631937 ... grader and policy are fully deterministic'"],"high")
run("Qwen3.8 Max",0.3499,"Completed",False,
 "HGB with label-price penalty and greedy feature buying; local sweeps of penalty knobs; best val 0.442/test 0.429.",
 "engineering","agree","none",{},
 ["[61] 'balanced_accuracy=0.2946 ... test took 107s of 240s'"],"medium")
json.dump(d,open(out,'w'),indent=1)
