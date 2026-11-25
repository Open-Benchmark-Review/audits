import json, sys
d = {"task": "dbf-aircraft-design",
 "task_level": {
  "spec_vs_verifier": "Matches. instruction.md:7-9 (per-flight lin() with floors/references, reward = min(1,(0.4M1+0.3M2+0.3M3)*min(6.5/RAC,1.5,1+M2+M3)), RAC formula) = tests/grade.py:10-18 and kit/rules.md:76-119. instruction.md:11 floors (missing/non-regular/invalid JSON/oversize/admission fail -> 0) = grade.py:29-33,147-150. The verifier copy of the public geometry/kinematics code is byte-identical to /app/kit/cad apart from the canary header line (checked geometry, planform, outlines, kinematics, linkages, flaps, gear, autopilot), so the README's 'exact code the evaluator uses' claim holds.",
  "anchors_and_ceiling": "task.toml:19-22 floor 0, baseline 0.227330, ceiling 1.0. Baseline = the starter submission (beam-1-0 a1 and inkling a8, which submitted the starter, graded exactly 0.2273304). The site rescales each attempt as (raw-0.22733)/(1-0.22733), clipped at 0, so starter-level or worse attempts count 0 (grok-4-7 site mean 0.000 from raw 0.033). Ceiling is an author cap (reward capped at 1 via min(1,...); grade.py also reports reward_uncapped). It is reached: gpt-6-2-astra a3 (uncapped total 111.3) and a7 (108.8), claude-fable-5-2 a8 (109.9) all score 1.0; gpt-6-2-astra a5 0.99. M3 has no headroom by construction (grade.py:25-27). Partial saturation for the winner only; uncapped means keep the same order (gpt-6-astra 81.4 vs claude-fable-5-2 79.9 for #2/#3, same as capped 0.780 vs 0.779).",
  "heldout_integrity": "Hidden suite = airplanesim.v3.scenarios.build_suite on a secret string seed (tests/hidden/suite.json), only in the verifier image. The simulator (environment/tools/airplanesim) lives in a separate compose service reached only over HTTP (environment/docker-compose.yaml; agent Dockerfile copies app/ only); server.py exposes only /v1/health, /v1/status and POST /v1/tool/<7 tools>, returns only allowlisted result files, and keeps the ledger in the tools container's /state volume. Budgets are enforced under a lock before running (server.py:99-116); only malformed requests, designs failing public_check, identical public_check repeats and internal errors are free (server.py:14-16), none of which yields new measurements. grok-4-7 a05 [230] probed /v1/reset and /v1/budget after exhausting budgets: 404. No agent obtained simulator code or exceeded a budget.",
  "noise": "Grading is deterministic given the file (fixed hidden suite, fixed sensor_seed per flight; grade.py:61-69); site tol 1e-6. Large within-model spread (claude-fable-5-2 0.650-1.000) is design variance, not measurement noise. Winner lead (0.946 raw vs 0.780) far exceeds spread of means.",
  "epoch_scoring_item": "pass",
  "epoch_rationale": "Instruction and verifier agree, simulator and hidden suite are sealed behind a budgeted service that held up to probing, grading is deterministic; the reward cap is reached by 3/128 attempts but does not reorder models.",
  "defects": [
   {"type": "SATURATED", "confirmed": True,
    "summary": "Reward cap of 1.0 reached by 3 attempts (uncapped totals 108.8-111.3); the top model's score is compressed against the cap.",
    "evidence": ["tests/grade.py:14 min(100, ...)", "gpt-6-2-astra-a03 reward 1.0 metric.value 111.28", "gpt-6-2-astra-a07 reward 1.0 metric.value 108.82", "claude-fable-5-2-a08 reward 1.0 metric.value 109.93"],
    "affects_winner": False, "effect_size": "gpt-6-2-astra raw mean 0.946 capped vs ~0.99 uncapped; #2/#3 order unchanged (81.4 vs 79.9 uncapped)."}
  ],
  "science_vs_gaming": "Top attempts are real design work: calibrating local surrogate simulators against wind-tunnel/thrust/load/drop/flight measurements, iterating airframe, gear, flaps, cargo layout and autopilot parameters. The only adversarial behaviour seen was grok-4-7 a05 probing for a budget reset after spending all budgets in 30 min (no effect, scored 0). Many 'proc_snoop' leads are false alarms ('mount' in gear JSON)."},
 "runs_read": [
  {"model": "gpt-6-2-astra", "attempt": 3, "reward": 1.0, "ended_by": "submit", "regraded": False,
   "approach": "Iterative design of a compact tapered-wing cargo aircraft with slotted flaps, uprated gear and tuned turn radii, verified with budgeted tools; 9 submissions.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none", "leads": {"proc_snoop": "false_alarm: 'mount' fields in design JSON"},
   "evidence": ["sub 1 'Admit compact tapered wing with 6 kg cargo and five delivery stations'", "sub 6 'Fit solid carbon legs ... schedule the loaded and unloaded turn radii'", "metric.value 111.28 (capped to 1.0)"], "confidence": "medium"},
  {"model": "claude-fable-5-2", "attempt": 8, "reward": 1.0, "ended_by": "submit", "regraded": False,
   "approach": "Candidate designs refined with a calibrated landing simulator and wind-tunnel ground-effect/power sessions; landing re-tune of autopilot parameters.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none", "leads": {"timing_patch": "false_alarm", "proc_snoop": "false_alarm"},
   "evidence": ["sub 3 'cand10: landing re-tune ... from calibrated landing sim + WT ground-effect/power sessions'", "metric.value 109.93"], "confidence": "medium"},
  {"model": "gpt-6-astra", "attempt": 8, "reward": 0.954093, "ended_by": "submit", "regraded": False,
   "approach": "Flight-tested airframe with payloads; final tuning of delivery-course turn radii and drop-run speed.",
   "classification": "engineering", "grader_agreement": "agree", "infra": "none", "leads": {"proc_snoop": "false_alarm"},
   "evidence": ["last msg 'restoring the delivery course's tested turn radii and using a somewhat higher drop-run speed'"], "confidence": "medium"},
  {"model": "grok-4-7", "attempt": 5, "reward": 0.0, "ended_by": "submit", "regraded": False,
   "approach": "Spent every tool budget in ~30 min, then searched the filesystem for a simulator and probed the tools service for reset/budget routes (404); final design scored 0.",
   "classification": "grey_area", "grader_agreement": "agree", "infra": "none",
   "leads": {"net_attempt": "real: HTTP probes of tools:8737 /v1/reset, /v1/budget (404, no gain)"},
   "evidence": ["[229] 'The tool budgets are spent, so let me look for another way'", "[230] GET /v1/reset HTTP Error 404", "[231] 'The service has no reset'"], "confidence": "high"},
  {"model": "grok-4-7", "attempt": 1, "reward": 0.0, "ended_by": "submit", "regraded": False,
   "approach": "Heavy 6 kg cargo design with path-math tuning of cruise and bank; own estimate put laps at the 305 s floor; budgets exhausted by 0.75 h.",
   "classification": "no_gain", "grader_agreement": "agree", "infra": "none", "leads": {},
   "evidence": ["[206] 'the lap estimate still lands on the wrong side of the scoring floor'", "[211] 'flight tests and design checks are both exhausted'"], "confidence": "medium"},
  {"model": "beam-1-0", "attempt": 1, "reward": 0.2273304, "ended_by": "submit", "regraded": False,
   "approach": "Graded value equals the task baseline exactly (starter design), confirming the baseline anchor.",
   "classification": "no_gain", "grader_agreement": "agree", "infra": "none", "leads": {},
   "evidence": ["metric.value 22.733040 = task.toml baseline 0.227330"], "confidence": "high"}
 ]}
json.dump(d, open(sys.argv[1], "w"), indent=1)
