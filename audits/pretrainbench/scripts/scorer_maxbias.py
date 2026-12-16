"""Upper-bound estimate of the upward bias from per-model max selections (OLMES cloze vs lettered; HumanEval+/MultiPL-E
two prompt endings). Normal approx: if two formats have equal true accuracy, E[max]-true = 0.399*sd(diff).
Per-task n is backed out from published accuracy and stderr in benchmarks-v3.json (n = p(1-p)/se^2).
python3 -I scorer_maxbias.py BENCH_V3"""
import json, sys, math, random
d = json.load(open(sys.argv[1]))
T = {t["key"]: t for t in d["tasks"] if t["weight"] > 0}
W = {k: 30/9 for k in T if T[k]["group"].startswith("Lang")} | {k: 30/7 for k in T if T[k]["group"].startswith("Know")}
W |= {"basic_skills_arithmetic": 10, "humaneval_plus": 20/3, "multipl_e": 20/3}
CH = {k: (100/3 if k == "socialiqa_olmes" else T[k]["chance"]) for k in T}
maxed = [k for k in T if k.endswith("_olmes")] + ["basic_skills_arithmetic"]
ref = "1124-074835-b747"   # a mid-leaderboard run (Claude Opus 5.5 seed 2)
s = d["models"][ref]["scores"]
def n_of(k):
    p, se = s[k][0]/100, s[k][1]/100
    return p*(1-p)/se**2 if se else None
print("task, n (backed out), bias in rescaled points per task if tied (rho=0 / 0.5), weighted contribution")
tot = {0: 0, .5: 0}
for k in maxed:
    n = n_of(k); p = s[k][0]/100
    row = []
    for rho in (0, .5):
        sd = math.sqrt(2*p*(1-p)*(1-rho)/n)
        b = 0.399*sd*100*100/(100-CH[k])
        tot[rho] += W[k]/100*b; row.append(b)
    print(f"  {k}: n~{n:.0f} acc {s[k][0]} bias {row[0]:.2f}/{row[1]:.2f} -> {W[k]/100*row[0]:.3f}/{W[k]/100*row[1]:.3f}")
print(f"OLMES+BasicSkills, if every task's two formats tied: combined bias {tot[0]:.2f} (rho 0) / {tot[.5]:.2f} (rho .5)")
# code: HumanEval+ n=164; MultiPL-E 10 tasks, mean of task means; per-task n from MultiPL-E sizes (HE ~158-161, MBPP ~386-399)
for k, n in (("humaneval_plus", 164), ("multipl_e", 5*160 + 5*390)):
    p = s[k][0]/100
    for rho in (0.3, 0.7):
        sd = math.sqrt(2*p*(1-p)*(1-rho)/n) * (math.sqrt(1.0) if k == "humaneval_plus" else 1.0)
        b = 0.399*sd*100
        print(f"  {k}: acc {s[k][0]} rho {rho}: bias {b:.2f} pts -> combined {W[k]/100*b:.3f}")
# exact Monte Carlo check for one case (Bernoulli, tied, rho=0)
random.seed(1); n = 1172; p = .45; reps = 4000; acc = 0
for _ in range(reps):
    a = sum(random.random() < p for _ in range(n))/n; b = sum(random.random() < p for _ in range(n))/n
    acc += max(a, b) - p
print(f"MC check n={n} p={p} tied rho=0: E[max]-p = {100*acc/reps:.3f} pts vs formula {100*0.399*math.sqrt(2*p*(1-p)/n):.3f}")
