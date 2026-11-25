import json,sys
D=sys.argv[1]
etl={"task":"streaming-etl-payments","first_pass":"fail",
"defects":[
 {"type":"SPEC (untold gap-halving reward; agents acted on the stated 69,389 ev/s cap)","result":"CONFIRMED",
  "evidence":"instruction.md:6 and CONTRACT.md:221 give clip(log(R*/800)/log(69389/800)) = min(1,(k+1)/20), full credit at step 19. tests/scoring.json:2-8 leaderboard reward is gap-halving to R_bound = step 24, full credit only from step 23 (169,407 ev/s). No environment file mentions 211758, gap-halving or 160215. Agents treated 69,389 as the cap: sonnet a6 [511] 'beyond 69K since that's capped and unrewarded'; gpt-6-2-astra a4 [837] 'score is capped at R times full 69k' (then did robustness work; graded step 20); gpt-6-2-astra a7 [1039] 'no point in making edits' once above 69k; gpt-6-astra a1 [118] local ramp schedule built to step 19 plus the 86,736 probe only. 69k-as-ceiling statements appear in 68 of 128 traces across 13 models.",
  "recomputed":"R* step per attempt read from each trace's metric.value (R* in ev/s; k=log(R*/1000)/log(1.25), integer to 1e-6); recomputed reward matches index reward for all 128. Steps: 74 zero, 13 at k=21, 9 at k=23, none at 22, 30/128 at or above k=19. Model means, reward (rank) vs task_reward (rank): fable-5-2 0.838 (1) vs 0.875 (2); gpt-6-1-sol 0.551 (2) vs 0.938 (1); opus 0.538 (3) vs 0.744 (5); gpt-6-2-astra 0.534 (4) vs 0.750 (4); gpt-6-astra 0.507 (5) vs 0.812 (3); ranks 6-16 unchanged. Bootstrap winner: reward fable 0.92; task_reward sol 0.44, fable 0.35. Pairwise P(sol>fable): 0.03 (reward) vs 0.65 (task_reward); P(sol>opus) 0.52 vs 0.90. Score drop: sol -0.387, fable -0.037."},
 {"type":"KNIFE_EDGE (no trial at step 22; bimodal 21/23)","result":"REJECTED",
  "evidence":"This follows from the stated rule (instruction.md:6 'at most one failed level forgiven'; ramp.py:70-73). If an attempt fails step 22 and then passes 23, R* = 23. R* = 22 requires passing 22 and then failing both 23 and 24. So outcomes pile up at 21 and 23 by design. On the reward curve, each single level is worth 0.135-0.157 (k21 0.708, k22 0.843, k23 1.0); the 0.29 gap spans two levels, not one cliff. Nothing suggests graded work was mis-scored.",
  "recomputed":"reward(k)=-ln(1-(k+1)/25)/ln20: k21 0.7078, k22 0.8431, k23 1.0. Observed counts k21=13, k22=0, k23=9."},
 {"type":"INFRA (gpt-6-1-sol a2 sandbox death graded on early submission)","result":"CONFIRMED",
  "evidence":"This is the cross-cutting early finding #5. It does not change the winner.",
  "recomputed":"Replacing a2 with the mean of sol's other attempts: reward 0.551->0.575 (still 2nd); task_reward 0.938->0.950."}],
"outcome":"counts",
"note":"The two-reward rule is met. Agents demonstrably built and tested to the instructed 69,389 ev/s cap, and the untold curve flips the point winner (sol 0.938 vs fable 0.875 under task_reward; fable 0.838 vs sol 0.551 on the leaderboard). It also moves sol from clearly above ranks 3-5 into a near-tie with them. Caveat: under the instructed score the top is near-saturated and sol vs fable is not decisive (P=0.65), so either way this task does not cleanly rank the top models on the stated objective."}
gpu={"task":"gpu4pyscf-jk-speed","first_pass":"unclear",
"defects":[
 {"type":"SPEC (untold gap-halving-on-linear-progress reward vs instructed ln G/ln 20.54)","result":"CONFIRMED as a mismatch; does not meet the counting bar",
  "evidence":"instruction.md:9 'Reward is clip(ln(G) / ln(20.54), 0, 1)'. tests/gate.py:293-299 task_reward_from_g; gate.py:308-329 reward_from_g with p=(G-1)/(G_full-1) and -log1p(-p)/ln20. Both are strictly increasing in G. Best G is 13.15 (gpt-6-2-astra a1), below both full-credit points (19.56 and 20.54). So no agent could have stopped at the instructed cap, and none acted on a cap.",
  "recomputed":"G read from each trace's metric.value; recomputed reward matches index for all 128. Per-attempt order violations: 0. Model means reward vs task_reward: gpt-6-2-astra 0.233 vs 0.770 (1st both); fable-5-2 0.167 vs 0.698; opus 0.144 vs 0.678; carbon 0.129 vs 0.650; sonnet 0.104 vs 0.587; ranks 1-5 and 10-16 identical. Only two flips: fable-5-1 vs argon (gap 0.0016 vs -0.0014) and sol vs gpt-6-astra (0.0056 vs -0.0036), both near-ties. Bootstrap winner gpt-6-2-astra 0.97 (reward) and 0.94 (task_reward)."},
 {"type":"INFRA (early sandbox deaths counted)","result":"CONFIRMED (cross-cutting #5)",
  "evidence":"gpt-6-2-astra a4 at 3.7h. Winner unchanged.",
  "recomputed":"Per first pass: gpt-6-2-astra 0.233->0.254 if replaced. No winner change."}],
"outcome":"does_not_count",
"note":"An untold monotone transform that preserves attempt order, the winner and every non-tied rank, with no attempt anywhere near either full-credit point. Under the rule this is a rescale, not a counted defect. Outside the rule: it compresses the task's spread about 3x and so its leaderboard weight, a reporting issue (early finding #10)."}
for t in (etl,gpu): json.dump(t,open(f"{D}/{t['task']}.json","w"),indent=1)
