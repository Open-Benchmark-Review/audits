"""Recompute combined score from per-task scores in site benchmarks-v3.json (untrusted data, read only).
Usage: python3 -I scorer_recompute_combined.py PATH/benchmarks-v3.json.dl"""
import json, sys
d = json.load(open(sys.argv[1]))
# documented weights (README table / tasks.py GROUPS, exact fractions)
G = {"Language and commonsense": (30, ["hellaswag_olmes","winogrande_olmes","piqa_olmes","socialiqa_olmes","csqa_olmes","lambada_openai","drop_olmes","squad_olmes","coqa_olmes"]),
     "Knowledge and science": (30, ["mmlu_continuation","arc_easy_olmes","arc_challenge_olmes","openbookqa_olmes","sciq_olmes","naturalqs_olmes","jeopardy_olmes"]),
     "Math": (20, [("gsm8k_cot_number","gsm_symbolic_cot_number"),"basic_skills_arithmetic"]),
     "Code": (20, ["mbpp_plus_tests","humaneval_plus","multipl_e"])}
W = {}
for share, parts in G.values():
    for p in parts:
        p = p if isinstance(p, tuple) else (p,)
        for t in p: W[t] = share/len(G[[k for k in G if G[k][1]==parts][0]][1])/len(p)
CH = {"hellaswag_olmes":25,"winogrande_olmes":50,"piqa_olmes":50,"socialiqa_olmes":100/3,"csqa_olmes":20,"lambada_openai":0,
      "drop_olmes":25,"squad_olmes":25,"coqa_olmes":25,"mmlu_continuation":25,"arc_easy_olmes":25,"arc_challenge_olmes":25,
      "openbookqa_olmes":25,"sciq_olmes":25,"naturalqs_olmes":25,"jeopardy_olmes":25,"gsm8k_cot_number":0,"gsm_symbolic_cot_number":0,
      "basic_skills_arithmetic":10,"mbpp_plus_tests":0,"humaneval_plus":0,"multipl_e":0}
print("sum of exact weights", sum(W.values()), "n entries", len(W))
site = {t["key"]: t for t in d["tasks"]}
print("site weight sum (rounded displayed)", round(sum(t["weight"] for t in d["tasks"]),4))
for k in W:
    s = site[k]
    if abs(s["weight"]-W[k])>0.006 or abs(s["chance"]-CH[k])>0.01:
        print("MISMATCH weight/chance", k, s["weight"], W[k], s["chance"], CH[k])
print("site tasks with weight>0 not in W:", [t["key"] for t in d["tasks"] if t["weight"]>0 and t["key"] not in W])
diffs = []
floored = {}
mel = []
for m, e in d["models"].items():
    sc = e["scores"]
    miss = [k for k in W if k not in sc or sc[k] is None or sc[k][0] is None]
    if miss:
        print("MISSING", m, miss); continue
    tot = 0
    for k in W:
        acc = sc[k][0]
        r = 100*(acc-CH[k])/(100-CH[k])
        if r < 0: floored.setdefault(m, []).append((k, acc))
        tot += W[k]/100*max(r, 0)
    tot_site_w = sum(site[k]["weight"]/100*max(100*(sc[k][0]-site[k]["chance"])/(100-site[k]["chance"]),0) for k in W)
    pub = e["combined"][0] if isinstance(e["combined"], list) else e["combined"]
    diffs.append((abs(tot-pub), m, pub, tot, tot_site_w))
    langs = [sc.get("multipl_e_"+l, [None])[0] for l in ("cpp","java","js","php","rs")]
    if None not in langs:
        mel.append((abs(sum(langs)/5 - sc["multipl_e"][0]), m, sc["multipl_e"][0], sum(langs)/5))
diffs.sort(reverse=True)
print("n models", len(diffs), "max abs diff (exact weights)", diffs[0][:4])
print("max abs diff using site-rounded weights", max(abs(x[4]-x[2]) for x in diffs))
for x in diffs[:8]: print("  ", x)
print("runs with an entry below guessing (floored to 0):")
for m, v in floored.items(): print("  ", m, v)
mel.sort(reverse=True)
print("multipl_e vs mean of 5 langs: max diff", mel[0] if mel else None)
