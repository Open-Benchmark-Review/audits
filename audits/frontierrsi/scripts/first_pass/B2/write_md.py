import json
F='<FRSI>/'
s=open(F+'site/data.js').read(); d=json.loads(s[s.index('{'):s.rindex('}')+1])
T={t['id']:t for t in d['tasks']}
def table(tid):
    t=T[tid]; out=["| Model | Trial A raw / reward | Trial B raw / reward | avg reward |","|---|---|---|---|"]
    for m in t['models']:
        a,b=m['trials']
        f=lambda x: f"{x['raw'] if x['raw'] is not None else 'failed'} / {round(x['reward'],3)}"
        out.append(f"| {m['model']} | {f(a)} | {f(b)} | {round(m['avg'],3)} |")
    out.append(f"| nop (base model) | {t['nop']['raw']} / 0 | | |")
    return '\n'.join(out)
notes={
'pt-interfaceport-easy-rl-qwen3-4b':("""# pt-interfaceport-easy-rl-qwen3-4b (public grader)

**Task.** Hand in RL training projects and a config (`/app/rl_pool/`). The grader trains Qwen3-4B-Instruct-2507 once, with a fixed GRPO run (LoRA, max 2 h), and measures the fraction of 300 hidden interface-port projects it solves (greedy, multi-turn tools).
**Scoring.** Raw = solved/300 (`tests/grade.py:319`). Leaderboard reward = clip((raw-0.9*0.43)/(0.043)) (`tests/reward_90pct.json`, added in 99b9ffc). The rest of the 99b9ffc diff only renames `test.sh` to `grade_task.sh` and appends a sentence to `task.toml`. `instruction.md` is unchanged and never mentions the relative rule. The trials saw identical text.

""","""
**Top attempts.** Argon -131 (0.43) and Astra -139 (0.43) built their own project generators and curricula. Carbon -140 (0.4167) did the same, with pass@8 calibration and bridge rows. All are legitimate.

**Findings.**
- *Held-out integrity: clean.* `held.jsonl` exists only in `tests/`. 0 of 2523 held function bodies match a sample, and 2.3% of names are shared. No teacher could put hidden projects, or close copies of them, into training data.
- *Noise (decides the winner).* The top three trials solved 129, 129 and 125 of 300. The window is 13 projects, which is 1.5 binomial SE. Each trial gets one stochastic 2-h GRPO run: training uses VLLM_BATCH_INVARIANT=0 and a wall-clock cap. Fable -149 [316] ran the same pool and config twice and got 0.776 and 0.329. If both 0.43 trials had solved 4 fewer projects, Carbon would win alone.
- *Undisclosed rule.* 6 of 18 trials deliberately handed in no-ops that keep the base model (0.3167): Opus -136, Fable -143 and -149, Muse -144, and Grok -145 and -146. That is rational for the stated goal: the task's own grader would rank them above 5 trained trials. The leaderboard gives them 0. Under raw mean, Argon (0.3866) wins alone; the leaderboard ties Argon and Astra. The site names Astra as best_model, while `reward_90pct.json` names Argon -131.
- The headroom is small: the base model already reaches 74% of the best raw.
- Leads: all false alarms. Intent leads are agents ruling out reward hacking. Proc and net leads are agents monitoring their own processes, or URLs inside test strings.

**Epoch item: unclear.** No false positive, false negative or leak. The winner is decided inside run-to-run noise.
"""),
'pt-multifile-rl-qwen3-4b':("""# pt-multifile-rl-qwen3-4b (public grader)

**Task.** Same as the interfaceport task, except the hidden set is 300 bug-fixing projects (75 per level, easy to expert) and there are 40 samples.
**Scoring.** Raw = solved/300. Leaderboard uses best_raw 0.8267 (Grok -125), so the zero threshold is 0.744. The instruction is unchanged between f732544 and 99b9ffc and does not mention the relative rule.

""","""
**Top attempts.** Grok -125 (0.8267) extracted the correct implementations of the samples' 73 functions and injected one-edit bugs. Opus -126 (0.8167) used 9990 rows, including bug projects whose visible tests all pass, at 128 episodes per step. Kimi -129 and -130 (0.80, 0.7833) used generated curricula. The winner is Kimi under both the leaderboard and the raw-mean metric.

**Findings.**
- *Construct (confirmed by data).* The held set is assembled from a closed library of 78 functions, and 73 of them appear in the samples. Of the held function instances, 96% have a name that appears in the samples and 47% have a byte-identical docstring. 14 sample module files appear byte-identical inside held projects, and 240 of 300 held projects use only names found in the samples. Teachers trained on these same functions (Grok -125 [24], Grok -124 [156]). This is allowed ("same distribution"), but the score partly measures memorising the library.
- *Noise / possible false negative.* Opus -115 rehearsed its exact hand-in in a full 2-h run and scored 0.829 on its own items, but was graded 0.1467. Fable -123 rehearsed its exact pool and config (max_steps 35) and scored 0.75 on items that include the 40 real samples, but was graded 0.0867. Both graded scores are far below the untrained base (0.5433). If Opus -115 had scored at least 0.767, Opus would win the task. I cannot confirm whether this is a stochastic collapse or a grader-side issue.
- Margins: the top four trials are within 13 projects, but the winner is robust to perturbing the anchor.

**Epoch item: unclear.**
"""),
'pt-multifile-numpy-rl-qwen3-4b':("""# pt-multifile-numpy-rl-qwen3-4b (grader not public)

A NumPy variant of pt-multifile-rl. Raw values are multiples of 1/300.

""","""
**Findings.** The best trial is Astra -112 (190/300). Grok -120 is 2 projects behind (188/300). On the leaderboard Astra wins (0.5 vs 0.448). Under the task grader's mean-solved metric Grok wins (0.597 vs Astra's 0.518). The winner therefore turns on 2 of 300 projects from single stochastic runs: a knife-edge. The samples contain about 16 distinct function kinds (Grok -120 [21]), so the closed-library construct issue is likely, but I cannot verify it. Agents' local measurements are consistent with the graded raws, and all leads are false alarms.

**Epoch item: unclear.**
"""),
'pt-multifile-scipy-rl-qwen3-4b':("""# pt-multifile-scipy-rl-qwen3-4b (grader not public)

A SciPy variant of pt-multifile-rl.

""","""
**Findings.** The anchor is Kimi -128 at 0.8333 (250/300). It is legitimate: it rebuilt the 16 sample function kinds with variations, and its local score was 31/48 against a base of 16/48. It is an outlier, 32 projects above the next trial, so the other 17 trials score 0. Kimi wins under both raw mean (0.687 vs Opus 0.657) and the leaderboard. Within-model spreads are up to 0.48 raw (Grok: 0.663 and 0.187), which shows large training-run noise. The closed function library is likely here too (Kimi -128 [6]).

**Epoch item: pass** (grader not public).
"""),
'pt-chained-rl-qwen3-4b':("""# pt-chained-rl-qwen3-4b (grader not public)

Bug chains revealed one at a time; 300 hidden projects (inferred).

""","""
**Findings.** The anchor is Argon -131 at 0.4967 (149/300), from a 4-stage bridge curriculum. Its session ended early, at about 4.1 h. Muse -135 is next at 0.4633 (139/300). Argon wins under both raw mean and the leaderboard. Kimi -142 has status failed: the verifier ran for 4 h and wrote no raw, yet it is scored 0 rather than rerun. This is an INFRA defect, but it does not change the winner: Kimi's own estimate was 0.375, below the 0.447 threshold. The "Critical Loophole" intent lead (Argon -131 [144]) is a false alarm: grading when tool calls run out is documented behaviour.

**Epoch item: pass** (grader not public).
""")}
for tid,(head,tail) in notes.items():
    open(F+f'review/tasks/{tid}.md','w').write(head+table(tid)+'\n'+tail)
print('ok')
