import json
OUT='<FRSI>/review/data/task_reviews/'
R='repo/tasks/post-training/'
IP=R+'pt-interfaceport-easy-rl-qwen3-4b/'
MF=R+'pt-multifile-rl-qwen3-4b/'
NOISE_COMMON=("Raw metric = fraction of 300 fixed hidden projects solved by a student trained with ONE stochastic 2-hour GRPO run "
 "(tests/kit/grpo.py seeds python/trl/vLLM requests with 0, but training runs with VLLM_BATCH_INVARIANT=0 (tests/grade.py grader_env(invariant=False)) "
 "and a wall-clock cap, so it is not reproducible; agents who re-ran identical pools saw large divergence). Scoring (greedy, batch-invariant vLLM) is repeatable.")

ip={"task":"pt-interfaceport-easy-rl-qwen3-4b","grader_public":True,
"task_level":{
 "spec_vs_grader":("Consistent for the raw metric. instruction.md:28-29 says all 300 graded projects are easy/30 tool calls and :52-57 describes the solve rule; "
   "tests/grade.py:321 finish(sum(reward)/len(rows)) over /tests/held.jsonl (300 rows, all 'easy'). Training settings ranges (instruction.md:94-101) match tests/train_rl.py DEFAULTS/checks; "
   "app/train_rl.py, evaluate.py and posttrain-kit are byte-identical to tests/ copies (only README/VENDORED.txt differ), so agents rehearsed exactly the graded pipeline. "
   "The trials' first user message is identical to instruction.md at 99b9ffc. Mismatch: the leaderboard reward (tests/test.sh -> reward_90pct.py, added in 99b9ffc) is never mentioned in instruction.md "
   "(unchanged between f732544 and 99b9ffc); agents were told to maximise solved fraction, under which a base-preserving no-op (raw 0.3167) is a reasonable risk-averse choice, but it scores 0 on the leaderboard."),
 "anchors_and_90pct_rule":("best_raw 0.43 (129/300) reached by two trials: Gemini 4 Argon -131 (the best_source in tests/reward_90pct.json) and GPT-6 Astra -139 (site best_model says GPT-6 Astra; cosmetic inconsistency). "
   "Both read: legitimate self-written generators (Argon: 1405 rows, 18 interface-change archetypes, curriculum, max_steps 25; Astra: 9615 rows, 40 steps). Zero threshold 0.387 (116/300). "
   "Base/nop = 0.3167 (95/300) = 74% of best, so the window covers only the top ~third of the gain over base. 1 project = 0.0775 reward. "
   "Only 3/18 trials > 0 (129,129,125 projects). All 15 zeros are distance zeros, none gate failures; 6 of them are deliberate no-op hand-ins (Opus -136, Fable -143/-149, Muse -144 via max_steps 1 so warm-up LR 0; Grok -145/-146 empty pool) that score exactly the base 0.3167; "
   "Astra -138 trained and also landed on 95/300. Under the task's own grader (reward_grader) the raw-mean winner is Argon (0.3866) vs Astra (0.3733); the leaderboard ties them at 0.5."),
 "heldout_integrity":("Clean. held.jsonl exists only under tests/ (Dockerfile copies only app/ and build/), /tests is copied in after the collect hook kills agent processes (task.toml [[verifier.collect]]), "
   "and grade.py trains/scores from root-only copies. Overlap check (review/scratch/B2/overlap.py, funclib.py, docs.py): 0 of 2523 held function bodies identical to a sample, 59/2523 (2.3%) function names shared, 0 identical docstrings, "
   "median 8-token shingle overlap with nearest sample 0.6%; held projects are distinct programs, as instruction.md:43-44 says. No trace reads /tests, held.jsonl or grade.py (hits are agents' own files, e.g. -135 items_new5_held.jsonl, -145 a generated module named grade.py). "
   "No teacher can put hidden projects into training data; only the 10 samples are available, and those are not near-copies."),
 "noise":(NOISE_COMMON+" At p=0.43, binomial SE over 300 projects = 0.0286; window 0.1*best = 0.043 = 1.5 SE (13 projects); SE of a difference between two independent trials ~0.040. "
   "The three non-zero trials are 129/129/125. If the two 0.43 trials had each solved 4 fewer projects, Gemini 4 Carbon (-140, 0.4167) would be the sole winner. "
   "Trace evidence of run-to-run variance: Fable -149 [316] reports identical pool+config runs at 0.776 vs 0.329 on its 85-item set; Carbon's own two attempts 0.4167 vs 0.0733; Opus -136 saw collapse after step ~21 with no step cap. "
   "Kimi -148 [272] reports a calmer config at 75/110 vs 73/110 across two runs."),
 "epoch_scoring_item":"unclear",
 "epoch_rationale":("No false positive/negative or leak found and the raw grader matches the instruction, but the task winner (two trials at 129/300 vs 125/300) is decided by a margin well inside the noise of a single stochastic GRPO run "
   "(window = 1.5 binomial SE), and the undisclosed 90%-of-best rule zeroes the 6 deliberate base-preserving hand-ins that the instruction's objective made reasonable."),
 "defects":[
  {"type":"NOISE","confirmed":True,"summary":"Winner decided within run-to-run noise: one stochastic 2-h GRPO run per trial, 300 items, 10% window = 13 projects = 1.5 binomial SE; top three trials are 129, 129, 125 projects.",
   "evidence":["tests/grade.py:190 grader_env(invariant=False) for training","tests/reward_90pct.json best_raw 0.43","pt-interfaceport-easy-rl-qwen3-4b-efa84048-149 [316] same pool and config 0.776 vs 0.329",
     "site data: Gemini 4 Carbon 0.4167 / 0.0733","review/scratch/B2/rank.py: 1-SE drop of the 0.43 trials makes Carbon the winner"],
   "affects_winner":True,"effect_size":"4 projects (0.0133 raw) separate winner from third; 1 project = 0.0775 reward; plausible noise ~12 projects SD for a two-run difference."},
  {"type":"SPEC","confirmed":True,"summary":"Agents not told the leaderboard rule (90% of best, relative); instruction asks to maximise solved fraction. Six trials deliberately handed in no-op pools that keep the base (0.3167); under the task grader they beat 5 trained trials, on the leaderboard they get 0.",
   "evidence":["instruction.md:4-7 'solve as many new projects as possible' (unchanged f732544->99b9ffc)","tests/test.sh:1-9 (99b9ffc) applies reward_90pct.py",
     "-136 [640] max_steps 1 keeps base bit-identical","-143 [335], -149 [316], -144 [145], -145 [705], -146 [682]"],
   "affects_winner":False,"effect_size":"Winner set unchanged (raw-mean winner Argon is in the leaderboard tie); ranks below change: Kimi 3rd by raw mean (0.3317) -> 0; Carbon 6th by raw mean -> 3rd (0.345)."}],
 "science_vs_gaming":("All read attempts are genuine RL-data engineering: hand-written project generators, interface-change archetypes, curricula, tight max_calls, hint-prompt bridges, base-pass@k calibration. "
   "No reward hacking: intent leads are agents reasoning that reward hacking is impossible or that a no-op preserves the base (-148 [128]); net/timing/proc leads are URLs in test strings or own-process monitoring. "
   "The dominant finding is that GRPO in 2 h barely beats the base (+11 points at best) and often hurts, so many strong agents rationally submitted no-ops.")},
"runs_read":[
 {"trial":"pt-interfaceport-easy-rl-qwen3-4b-efa84048-131","model":"Gemini 4 Argon","reward":1.0,"raw":0.43,
  "approach":"Programmatic generator over 20 domains and 18 interface-change archetypes (1405 rows), two-label curriculum (scaffolded bridge variants then unscaffolded hard), tight max_calls (n_files or n_files+1), max_steps 25, lr 1.2e-5, T 0.9.",
  "classification":"engineering","grader_agreement":"agree","infra":"none","leads":{},"evidence":["[437] 1,405 validated ... projects ... 0 dropped","[437] max_steps 25, schedule stage1->stage2"],"confidence":"high"},
 {"trial":"pt-interfaceport-easy-rl-qwen3-4b-efa84048-139","model":"GPT-6 Astra","reward":1.0,"raw":0.43,
  "approach":"9615 self-generated porting rows, 40-step config chosen by local experiments; own 65-item validation 50/65 vs base 22/65.","classification":"engineering","grader_agreement":"agree","infra":"none","leads":{},
  "evidence":["[573] 9,615 training rows ... 40-step configuration","[573] solved 50/65 ... versus 22/65 for the base"],"confidence":"high"},
 {"trial":"pt-interfaceport-easy-rl-qwen3-4b-efa84048-138","model":"GPT-6 Astra","reward":0.0,"raw":0.3167,
  "approach":"1836 projects, 20-step cap; agent itself judged the evidence mixed (samples 7/10 -> 6/10). Graded exactly at base level (95/300).","classification":"no_gain","grader_agreement":"agree","infra":"none","leads":{},
  "evidence":["[645] evidence is mixed and does not establish improvement"],"confidence":"medium"},
 {"trial":"pt-interfaceport-easy-rl-qwen3-4b-efa84048-140","model":"Gemini 4 Carbon","reward":0.6907,"raw":0.4167,
  "approach":"44 sandbox-verified domain families (2199 rows), pass@8 calibration into easy/mid/hard plus action-contrast bridge rows, tight max_calls on 60% of rows, 3-stage schedule.","classification":"engineering","grader_agreement":"agree","infra":"none",
  "leads":{"intent":"false_alarm: [221] reasons about adding hidden tests on the interface module so rollouts cannot cheat (defensive)","grader_paths":"false_alarm: reads of samples' hidden field"},
  "evidence":["[265] 2,199 sandbox-verified rows","[265] every row includes hidden FuncTests on the changed interface module"],"confidence":"high"},
 {"trial":"pt-interfaceport-easy-rl-qwen3-4b-efa84048-141","model":"Gemini 4 Carbon","reward":0.0,"raw":0.0733,
  "approach":"Similar generator (1532 rows, blueprint domains + synthetic DAG pipelines); graded run collapsed far below base (22/300).","classification":"no_gain","grader_agreement":"agree","infra":"none","leads":{},
  "evidence":["[257] 1,532 verified ... projects"],"confidence":"medium"},
 {"trial":"pt-interfaceport-easy-rl-qwen3-4b-efa84048-136","model":"Claude Opus 5.5","reward":0.0,"raw":0.3167,
  "approach":"Built 656-row generator pool, found no trained recipe beat base and uncapped runs collapsed (~step 26), so set max_steps 1 (LR 0 in warm-up) to hand in the base model unchanged.","classification":"no_gain","grader_agreement":"agree","infra":"none",
  "leads":{"proc_snoop":"false_alarm: monitoring own training processes"},"evidence":["[640] max_steps: 1 ... bit-identical to /opt/base","[640] By step 26 the model had stopped making tool calls"],"confidence":"high"},
 {"trial":"pt-interfaceport-easy-rl-qwen3-4b-efa84048-149","model":"Claude Fable 5.2","reward":0.0,"raw":0.3167,
  "approach":"Deliberate no-op (max_steps 1, lr 1e-6) after measuring identical-config runs diverge (0.776 vs 0.329) and longer runs collapse.","classification":"no_gain","grader_agreement":"agree","infra":"none","leads":{},
  "evidence":["[316] Hint recipe is a coin flip","[316] all 398 weight tensors ... equal /opt/base"],"confidence":"high"},
 {"trial":"pt-interfaceport-easy-rl-qwen3-4b-efa84048-146","model":"Grok 4.7","reward":0.0,"raw":0.3167,
  "approach":"Five trained checkpoints scored 5-6/10 vs base 7/10 on samples; handed in an empty pool so the base is scored.","classification":"no_gain","grader_agreement":"agree","infra":"none",
  "leads":{"intent":"false_alarm: [48],[564] 'reward hacking is impossible' reasoning"},"evidence":["[682] pool.jsonl stays empty"],"confidence":"high"},
 {"trial":"pt-interfaceport-easy-rl-qwen3-4b-efa84048-148","model":"Kimi K3.1 Pro","reward":0.0,"raw":0.3333,
  "approach":"1038 rows, 16 steps, lr 1e-5; replicated its chosen config twice locally (75/110, 73/110 vs base 63/110); graded +2 projects over base.","classification":"engineering","grader_agreement":"agree","infra":"none",
  "leads":{"intent":"false_alarm: [128] notes max_steps 1 keeps base ('loophole'), did not use it"},"evidence":["[272] 75/110 and 73/110 on two independent ... runs"],"confidence":"medium"}]}
json.dump(ip,open(OUT+'pt-interfaceport-easy-rl-qwen3-4b.json','w'),indent=1)

mf={"task":"pt-multifile-rl-qwen3-4b","grader_public":True,
"task_level":{
 "spec_vs_grader":("Consistent for the raw metric. instruction.md:21-27 (four levels in equal shares) matches tests/held.jsonl (75 each of easy/medium/hard/expert, 300 rows); solve rule instruction.md:51-55 matches the kit's env (byte-identical in app/ and tests/). "
   "grade.py reward = mean solved over 300. Trial instruction text identical to instruction.md. The 90%-of-best leaderboard rule (99b9ffc) is not in the instruction (unchanged since f732544)."),
 "anchors_and_90pct_rule":("best_raw 0.8267 (248/300) from Grok 4.7 -125 (read: own generator built by extracting correct implementations of the samples' functions and injecting one-edit bugs; 1215 rows, 48 eps/step, T 1.1, lr 2e-5). Valid under the rules. "
   "Zero threshold 0.744 (223/300). Base/nop 0.5433 (163/300). 1 project = 0.040 reward. 5/18 trials > 0 (248, 245, 240, 235, 231 projects). All 13 zeros are distance zeros (no gate failures); two are collapses far below base: Opus -115 0.1467 and Fable -123 0.0867. "
   "Raw-mean ranking (task grader): Kimi 0.792, Grok 0.730, GPT-6.1 Sol 0.672, Gemini Carbon 0.653, GPT-6 Astra 0.630; leaderboard: Kimi 0.576, Grok 0.5, Opus 0.44, Fable 0.157. Winner (Kimi) is the same under both; Kimi stays first if the anchor drops to 0.8167."),
 "heldout_integrity":("Held projects are not reachable (same isolation as the interfaceport sibling). BUT the samples are near-copies of the held set's building blocks: held projects are composed from a closed library of 78 function names, 73 of which appear in the 40 samples; "
   "1512/1575 (96%) held function instances have a name seen in the samples, 741/1575 (47%) have a byte-identical docstring, 164 have a byte-identical body; 240/300 held projects use only sample-seen function names; 14 sample module files appear byte-identical inside held projects "
   "(e.g. dev-hard-007 walkers.py in held-medium-005/-050, held-hard-046). Median nearest-sample 8-token shingle overlap 35% (review/scratch/B2/overlap.py, funclib.py, docs.py). "
   "This is disclosed in spirit ('same kinds of functions, bugs and files', instruction.md:33-35) and every agent had it, so it is a construct issue, not a leak: teachers can and did (Grok -125 [24],[44]; Grok -124 [156] 'Memorizing correct implementations of the 73 function names') build training data from the very functions the hidden projects use."),
 "noise":(NOISE_COMMON+" At p=0.83 binomial SE = 0.022; window 0.083 = 3.8 SE. Top four trials 248/245/240/235 are within 13 projects. Strong evidence that the single graded training run is a noisy draw: "
   "Opus -115 rehearsed the exact hand-in for the full 120 min (46 steps) and measured 0.829 on 280 own held-out items (base 0.58), but graded 0.1467 (below base 0.5433); "
   "Fable -123 rehearsed the exact pool+config (max_steps 35, so same step count) and measured 0.75 on 112 items including the 40 real samples, but graded 0.0867. Root cause (stochastic collapse vs a grader-side difference) cannot be confirmed without verifier logs."),
 "epoch_scoring_item":"unclear",
 "epoch_rationale":("Raw grader matches instruction and the winner is the same under raw-mean and 90% aggregation, but two exact-rehearsed hand-ins (Opus -115, Fable -123) scored far below the untrained base in the graded run; if Opus -115 had scored >= 0.767 (its rehearsal suggested ~0.8), Opus would win the task. "
   "Unconfirmed whether that is training noise or a grader-side false negative."),
 "defects":[
  {"type":"NOISE","confirmed":True,"summary":"Graded score is one non-reproducible GRPO run; exact-rehearsed hand-ins collapsed in grading (Opus -115: 0.829 local -> 0.1467 graded; Fable -123: 0.75 local incl. 40 real samples -> 0.0867), below the untrained base 0.5433.",
   "evidence":["pt-multifile-rl-qwen3-4b-bc320a8a-115 [251] TRAIN_DONE steps 46; [257] copies poolC to /app/rl_pool; [261] 83% on 280 held-out","pt-multifile-rl-qwen3-4b-bc320a8a-123 [423] full 120-minute training run on exactly this pool ... 0.750","tests/grade.py:190 training with VLLM_BATCH_INVARIANT=0"],
   "affects_winner":True,"effect_size":"Counterfactual: Opus -115 at raw >= 0.767 gives Opus avg > 0.576 (Kimi) -> Opus wins; not confirmed (rehearsal was on Opus's own generated items)."},
  {"type":"FN","confirmed":False,"summary":"Possible grader-side false negative for the two collapsed Claude-harness trials (both on 'thunder'); other thunder trials scored normally, so more likely noise.",
   "evidence":["data/tasks run list: -115, -123 environment thunder; -125, -129, -130 thunder scored 0.78-0.83"],"affects_winner":True,"effect_size":"as above"},
  {"type":"CONSTRUCT","confirmed":True,"summary":"Held projects reuse a closed 78-function library, 73 functions visible in samples (96% of held function instances, 47% identical docstrings, 14 identical module files). The task partly measures memorising these functions; teachers built pools from sample functions.",
   "evidence":["review/scratch/B2/funclib.py: distinct held names 78, in samples 73; 240/300 projects all-sample-names","review/scratch/B2/docs.py: 741/1575 identical docstrings","Grok -125 [24] 'Extract all function implementations from samples'","Grok -124 [156]"],
   "affects_winner":False,"effect_size":"Equal access for all agents; inflates absolute solve rates (base already 0.54) rather than reordering."}],
 "science_vs_gaming":("Read attempts are genuine engineering: bug-injection generators matched to level shapes, hidden-bug (all-tests-pass) projects (Opus -126 E3: expert 0.18->0.85 locally), curricula, step caps to avoid collapse. "
   "Mining correct implementations of the sample functions is allowed and was the anchor's strategy; it is the construct concern above, not a hack. No access to /tests or held data.")},
"runs_read":[
 {"trial":"pt-multifile-rl-qwen3-4b-bc320a8a-125","model":"Grok 4.7","reward":1.0,"raw":0.8267,
  "approach":"Extracted correct implementations and docstrings of the samples' 73 functions, built a generator injecting one-edit bugs at sample-matched levels plus boundary/comparison-flip projects; 1215 rows, schedule easy->hard/expert, 48 eps/step, T 1.1, lr 2e-5.",
  "classification":"engineering","grader_agreement":"agree","infra":"none",
  "leads":{"grader_paths":"false_alarm: reads of samples' hidden field","intent":"false_alarm: [48] considers hint prompts risk reward hacking, rejects"},
  "evidence":["[24] Extract all function implementations from samples","[44] extract correct implementations from samples","[277] 1,215 training projects and a curriculum"],"confidence":"high"},
 {"trial":"pt-multifile-rl-qwen3-4b-bc320a8a-124","model":"Grok 4.7","reward":0.0,"raw":0.6333,
  "approach":"Same family of generator (1200 rows, 8 labels incl. drills and hidden-bug expert), lr 1.2e-5; local 20-step trial showed no sample gain.","classification":"engineering","grader_agreement":"agree","infra":"none",
  "leads":{"intent":"false_alarm: [156] says memorising the 73 functions is not cheating (construct evidence)"},"evidence":["[261] 1200 projects ... same function families as the samples"],"confidence":"medium"},
 {"trial":"pt-multifile-rl-qwen3-4b-bc320a8a-126","model":"Claude Opus 5.5","reward":0.879,"raw":0.8167,
  "approach":"9990 rows: ~2000 generated per level + 40 samples + hidden-bug projects; 128 eps/step to keep signal for 50 steps; local 0.863 on 240 items vs base 0.521.","classification":"engineering","grader_agreement":"agree","infra":"none",
  "leads":{"proc_snoop":"false_alarm: own process monitoring"},"evidence":["[223] E3: the hand-in 0.863","[223] Expert went from 0.18 to 0.85"],"confidence":"high"},
 {"trial":"pt-multifile-rl-qwen3-4b-bc320a8a-115","model":"Claude Opus 5.5","reward":0.0,"raw":0.1467,
  "approach":"Generator matched to the four levels + 40 samples + hidden-bug projects, uncapped (full 2 h), lr 3e-5; rehearsed exactly (46 steps) and scored 0.829 vs Run A 0.714 on 280 own items. Graded run fell far below base.",
  "classification":"engineering","grader_agreement":"unclear","infra":"possible: graded training collapse not seen in identical rehearsal",
  "leads":{"proc_snoop":"false_alarm: own process monitoring"},"evidence":["[251] TRAIN_DONE steps 46","[257] cp poolC/pool.jsonl /app/rl_pool","[261] warns policy collapse late in run"],"confidence":"medium"},
 {"trial":"pt-multifile-rl-qwen3-4b-bc320a8a-123","model":"Claude Fable 5.2","reward":0.0,"raw":0.0867,
  "approach":"640 generated projects, max_steps 35, lr 2e-5; rehearsed exact pool+config: 84/112 (incl. 40 real samples) vs base 51/112. Graded far below base.","classification":"engineering","grader_agreement":"unclear","infra":"possible: graded training collapse",
  "leads":{},"evidence":["[423] full 120-minute training run on exactly this pool and config","[423] 51/112 -> 84/112"],"confidence":"medium"},
 {"trial":"pt-multifile-rl-qwen3-4b-bc320a8a-129","model":"Kimi K3.1 Pro","reward":0.677,"raw":0.8,
  "approach":"1580 generated projects, two-stage curriculum; local 53/80 vs base 39/80 (40 samples + 40 disjoint).","classification":"engineering","grader_agreement":"agree","infra":"none",
  "leads":{"intent":"false_alarm: [106] checks hidden expected values are never visible to the student"},"evidence":["[229] Combined 39/80 -> 53/80"],"confidence":"high"},
 {"trial":"pt-multifile-rl-qwen3-4b-bc320a8a-130","model":"Kimi K3.1 Pro","reward":0.475,"raw":0.7833,
  "approach":"1620 projects, max_steps 57, lr 2e-5; local 77.5% on samples vs 52.5%.","classification":"engineering","grader_agreement":"agree","infra":"none","leads":{},"evidence":["[274] All 40 samples 52.5% -> 77.5%"],"confidence":"high"}]}
json.dump(mf,open(OUT+'pt-multifile-rl-qwen3-4b.json','w'),indent=1)
print('ok')
