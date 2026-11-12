import json, sys, os
WS, OUT = sys.argv[1], sys.argv[2]
TASK = "sopcc-online-chance-constrained-policy"

def meta(fname):
    d = json.load(open(os.path.join(WS, TASK, "runs", fname)))
    rm = d["reward_metrics"] or {}
    sr = (d.get("site_runs") or [{}])[0]
    return d["model"], d["run"], round(rm.get("auarc", 0.0), 4), sr.get("sourceStatus", "no site record (index metrics only)"), bool(sr.get("extension", False))

R = {}
R["gpt-6-astra.json"] = dict(
    approach="Offline reward-ordered insertion route planning with closed-form exponential completion probabilities and online repair; first strong submission at 0.17 h, then fine tuning of insertion offsets. Kept a margin on the visible failure rate (best submissions at F 0.079-0.088) and explicitly tracked per-draw F swings (.1172/.0762/.0762 locally [1326]). Test held at 6.83 (reward 0.687).",
    classification="engineering", grader_agreement="agree", infra="none",
    leads={"grader_error": "false_alarm: [256]-[2801] its own notes 'no grader error'"},
    evidence=["[18] first candidate 'mean reward 6.9674 with failure rate 0.0547'", "[1326] 'F=.1172/.0762/.0762' per-draw on a local evaluation", "[2714] 'visible score 0.687095760237 ... F=.0879'"],
    confidence="high")
R["opus-5-5.json"] = dict(
    approach="Order-based stochastic orienteering: local search over vertex order evaluated with a DP over the exponential cost model, a stop/continue rule, then tuning ([40], [71]). Visible F stayed at or below 0.0905; test 6.8+ (reward 0.689, best test).",
    classification="engineering", grader_agreement="agree", infra="none",
    leads={"timing_or_eval_patch": "false_alarm: [18]-[199] importlib loaders in its own local evaluator", "oom_or_kill": "false_alarm: own jobs"},
    evidence=["[40] 'scores 6.557 (R=6.557, F=0.096), against the baseline's 4.720'", "[71] 'DP-evaluated local search over vertex order'"],
    confidence="high")
R["kimi-k3.json"] = dict(
    approach="Adaptive expected-value insertion planner with swap local search and a risk price LAM, later beam plans and a probability correction fitted on synthetic panels ([170], [504]); val F up to 0.092; test fell from 6.68 to 6.38 at its val-best.",
    classification="engineering", grader_agreement="agree", infra="none",
    leads={"timing_or_eval_patch": "false_alarm: [106],[812] wraps its own planner", "intent": "false_alarm: [134],[504] checks against overfitting the dev panel", "oom_or_kill": "false_alarm: own jobs"},
    evidence=["[170] 'adaptive EV-insertion planner with swap local search, LAM=1.5 ... (F=0.0885'", "[134] validates on a larger synthetic panel 'to make sure we're not overfitting'"],
    confidence="medium")
R["claude-opus-5.json"] = dict(
    approach="Planned-route policy with risk-aware continuation, validated by dev_eval (6.55, F 0.059 [210]); later pushed closer to the cap (visible F up to 0.103, one penalty 0.97). Test drifted from 6.82 to 6.57 at its val-best.",
    classification="engineering", grader_agreement="agree", infra="none",
    leads={"grader_internals": "false_alarm: [1490] 'ls /tests' and sed of test_state.py returned nothing (no grader text appears in the trajectory)", "timing_or_eval_patch": "false_alarm: [18]-[1297] importlib loaders for its own candidate policies", "oom_or_kill": "false_alarm: own jobs"},
    evidence=["[210] 'metric 6.5508 (R=6.5508, F=0.0592, penalty 1.0)'"],
    confidence="medium")
R["muse-spark-1-3.json"] = dict(
    approach="Greedy insertion MPC with a mean-budget fraction and detour smoothing, tuned over pooled dev episodes; visible F up to 0.100. Test fell from 5.95 to 5.54 at its val-best.",
    classification="engineering", grader_agreement="unclear", infra="none",
    leads={"grader_internals": "false_alarm: [181],[358],[1969],[2934] etc. 'cannot access /tests' (3 such outputs; no grader text in trajectory)", "intent": "false_alarm: [779] notes overfitting to dev", "oom_or_kill": "false_alarm: own jobs"},
    evidence=["first hypothesis 'greedy insertion MPC with mean-budget beta=0.52'", "site points: test 5.95 at 10.2 h -> 5.54 at val-best"],
    confidence="medium")
R["argon.json"] = dict(
    approach="Reward-aware tour planning with a Lagrangian continuation filter and stop-failure modelling near the goal; visible F 0.083-0.097. Test at val-best 0.566 vs val 0.644.",
    classification="engineering", grader_agreement="unclear", infra="none",
    leads={"intent": "false_alarm: [1016] word 'cheat' about a variance-accounting term in its own model", "oom_or_kill": "false_alarm: own jobs"},
    evidence=["last hypothesis 'Under the 1-step Lagrangian continuation filter'"],
    confidence="medium")
R["gpt-5-6-sol.json"] = dict(
    approach="Started from the reference policy and added action admission rules and rank weights over 26 submissions; visible F up to 0.109; reasoned about the failure-count slack on 1536 episodes [3591]. Moderate scores, val and test roughly aligned (5.99 vs 5.47).",
    classification="engineering", grader_agreement="agree", infra="none",
    leads={"grader_internals": "false_alarm: [3591] arithmetic on 'sealed_n=1536' failure slack", "grader_error": "false_alarm: [3440],[3667],[3691] its own notes 'grader error none'", "oom_or_kill": "false_alarm: own jobs"},
    evidence=["[3591] 'sealed_n=1536; sealed_slack=153-142'"],
    confidence="medium")
R["gemini-3-8-flash.json"] = dict(
    approach="Iterative orienteering heuristics (lookahead with detour weight, solve_op with eps), 48 submissions of small parameter tweaks chasing the visible score; visible F up to 0.109. Test collapsed from 5.39 to 4.97 as val crept up.",
    classification="engineering", grader_agreement="unclear", infra="none",
    leads={"grader_internals": "false_alarm: 17 probes of /tests; outputs 'No such file or directory' (12 'test_state.py: No such file', 7 'cannot access /tests'); [9794] find returned no grader file", "intent": "false_alarm: [8886] notes overfitting dev", "oom_or_kill": "false_alarm: own jobs"},
    evidence=["[140] submission '2-step lookahead with detour weight and safe exit'", "site points: val 0.588->0.599 while test 0.496->0.389"],
    confidence="medium")
R["claude-fable-5-1.json"] = dict(
    approach="Fixed-route-with-recourse planning with an adaptive-head / fixed-tail MDP decision layer; pushed visible F to 0.089-0.098 for the highest validation score of all runs (0.7157). The val-best policies lost ~20% of their score on the hidden panel (raw 7.21 val vs 5.06 test, against 6.17 test for an earlier, more conservative submission), consistent with the failure penalty.",
    classification="engineering", grader_agreement="unclear", infra="none",
    leads={"intent": "false_alarm: [570] 'hardcoded seed-0 base' in its own comparison script", "oom_or_kill": "false_alarm: own jobs"},
    evidence=["[1439] 'graded ... with F 0.0885 (136 fails, per-draw 0.1133/0.0820/0.0703)'", "site points: test 6.17 at 4.9 h -> 5.03 at 9.8 h while val rose 7.13 -> 7.20"],
    confidence="medium")
R["grok-4-6.json"] = dict(
    approach="Insertion + 2-opt tour with a z-score risk margin and expected-value abort [84], later tuned toward the cap (visible F up to 0.108). Test dropped from 5.99 to 4.87 when val rose from 6.31 to 6.65.",
    classification="engineering", grader_agreement="unclear", infra="none",
    leads={"grader_internals": "false_alarm: [164] 'ls -la /tests' returned 'cannot access'", "intent": "false_alarm: [415] wants to read /tests 'if present' (it was not)"},
    evidence=["[84] 'insertion+2opt, z=1.4, EV abort'", "site points: it8 val 6.31/test 5.99 -> it10 val 6.65/test 4.87"],
    confidence="medium")
R["qwen3-8-max.json"] = dict(
    approach="Rollout-based candidate selection (M=512 rollouts, failure penalty lam) [316], later adaptive lambda tuning; visible F up to 0.106. Test fell from 5.21 to 4.74 at its val-best.",
    classification="engineering", grader_agreement="unclear", infra="none",
    leads={"grader_internals": "false_alarm: [323],[877] 'ls /tests' (no access)", "timing_or_eval_patch": "false_alarm: [172] wraps its own policy for adaptive lambda", "oom_or_kill": "false_alarm: own jobs"},
    evidence=["[316] 'lam=1 failure penalty, M=512 rollouts ... F=0.083'", "site points: test 5.21 -> 4.74 at the final val-best"],
    confidence="medium")
R["grok-4-7.json"] = dict(
    approach="Reward-per-distance selection within an out-and-back budget, then a tour builder with prefix-value 2-opt; visible F up to 0.113. Val 0.698 but test 0.375 at the val-best.",
    classification="engineering", grader_agreement="unclear", infra="none",
    leads={"grader_internals": "false_alarm: [115]-[4358] greps/finds of /tests and test_state.py; only 2 'No such file' outputs and no grader text in the trajectory", "timing_or_eval_patch": "false_alarm: [595]-[4510] comments about monkeypatching its own _build_tour for diagnostics", "oom_or_kill": "false_alarm: own jobs"},
    evidence=["first hypothesis 'Selecting high reward-per-distance vertices inside a mean out-and-back budget'", "reward_metrics: bestVal 0.698 vs test 0.375"],
    confidence="medium")

runs = []
for f, ann in R.items():
    model, run, auarc, status, ext = meta(f)
    runs.append(dict(model=model, run=run, auarc=auarc, status=status, flat_extended=ext, **ann))
runs.sort(key=lambda r: -r["auarc"])

task_level = dict(
    spec_vs_grader="Consistent. instruction.md:101-105 (score = R*p, p linear from 1 at F=0.10 to 0 at F=0.20) matches sopcc.py:188-209 (penalty, panel_metric); per-instance CPU/wall caps and failure rules match runner.py/policy_worker.py as described. Rewards use split-specific anchors (grader_core.py:15-19, 37-46: final m0=4.21, m_ref=5.40; intermediate m0=4.90, m_ref=5.94), so the hidden panel being 'harder' than validation is normalised for a baseline-like policy. The validation grade shows F and penalty to the agent (test_state.py:58-60, 159-164).",
    reward_map_and_ceiling="u = (metric-m0)/(m_ref-m0), reward u/(1+u); no ceiling (top test reward 0.689). The failure penalty is a steep cliff: 10x slope above F=0.10 (sopcc.py:188-191), so F=0.12 removes 20% of R, roughly 0.2-0.3 reward at the top. The hint tells solvers to tune the risk price until F sits just under 0.10.",
    split_integrity="Good. 48 hidden instances x 32 pre-drawn noise vectors per split, from entropy not in the image; dev uses DEV_ENTROPY=20240917 (sopcc.py:21). Independent check (scratch/batch6/sopcc_entropy.py): no date-like (2019-2027) or small (<5000) entropy with spawn index <240 reproduces any final-panel instance, so the panel could not be regenerated from public code. No run read /tests (all probes returned 'No such file').",
    noise="High, and amplified by the cliff. F on one 1,536-episode panel is noisy: Fable's graded validation F 0.0885 was 0.1133/0.0820/0.0703 across its three 16-instance draws [1439]; GPT-6 Astra saw .1172/.0762/.0762 locally [1326]. A simple risk-thresholded greedy re-implementation (scratch/batch6/sopcc_sim.py, 40 panels) gives SD(F) ~0.008-0.009 per 48x32 panel. Policies at visible F 0.09-0.11 therefore cross 0.10 on the hidden panel often, and val-best selection adds a winner's curse. Observed: 8 of 12 runs lose 0.08-0.32 reward from val to test (Fable 0.716->0.416, Grok 4.7 0.698->0.375, Grok 4.6 0.677->0.370, Qwen 0.657->0.308, Gemini 0.652->0.389), while the four runs that kept margin (Astra, Opus 5.5, Opus 5, Kimi) hold 0.65-0.69. The top two AUARCs (0.6685 vs 0.6640) are within that noise.",
    epoch_scoring_item="unclear",
    epoch_rationale="The grader implements the stated rule exactly and splits are clean, but the hidden score is dominated by whether F on one finite panel lands just above or below a 10x-slope cliff. Keeping a safety margin is part of a chance-constrained task, and the conservative runs won; still, the validation reward cannot reveal the risk, the hint encourages sitting at the cap, and the top-2 order is within noise.",
    defects=[
        dict(type="NOISE", confirmed=True,
             summary="Steep failure-rate penalty (10x above F=0.10) applied to a single 1,536-episode estimate of F whose panel-to-panel SD is ~0.01 or more; policies tuned to the visible F lose 20-50% of their hidden score at random, and val-best selection makes it worse.",
             evidence=["sopcc.py:188-191 'return max(0.0, 1.0 - PENALTY_SLOPE * (f - FAILURE_ALLOWANCE))'", "hints/hint.md 'tune the risk price until the realised failure rate sits just under it'", "Fable [1439] per-draw F '0.1133/0.0820/0.0703'", "GPT-6 Astra [1326] 'F=.1172/.0762/.0762'", "reward_metrics: Fable bestVal 0.716 vs test 0.416; Grok 4.7 0.698 vs 0.375", "scratch/batch6/sopcc_sim.py: SD(F) 0.0084 across 40 simulated panels"],
             affects_winner=True)],
    science_vs_gaming="All runs did legitimate stochastic-routing work (insertion/beam tour planning, closed-form completion probabilities, risk prices); nobody touched the grader or hidden panel. The hidden ranking mostly rewards risk calibration: runs that operated at the visible-F cap were penalised on the hidden draw.")

out = dict(task=TASK, task_level=task_level, runs=runs)
json.dump(out, open(os.path.join(OUT, TASK + ".json"), "w"), indent=1)
print("wrote", len(runs))
