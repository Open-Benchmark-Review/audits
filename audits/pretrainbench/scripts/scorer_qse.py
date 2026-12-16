"""Question-sampling SE of the combined score from per-task stderrs (independent tasks, linear, floor ignored)
vs published combined SE and ci95, and vs seed-to-seed SD per agent.
python3 -I scorer_qse.py BENCH_V3 RUNS_JSON"""
import json, sys, math, statistics as st
d = json.load(open(sys.argv[1])); runs = json.load(open(sys.argv[2]))
T = {t["key"]: t for t in d["tasks"] if t["weight"] > 0}
W = {k: (30/9 if T[k]["group"].startswith("Lang") else 30/7 if T[k]["group"].startswith("Know") else None) for k in T}
W.update({"gsm8k_cot_number": 5, "gsm_symbolic_cot_number": 5, "basic_skills_arithmetic": 10, "mbpp_plus_tests": 20/3, "humaneval_plus": 20/3, "multipl_e": 20/3})
CH = {k: (100/3 if k == "socialiqa_olmes" else T[k]["chance"]) for k in T}
ratios = []; out = {}
for m, e in d["models"].items():
    s = e["scores"]
    var = sum((W[k]/100 * 100/(100-CH[k]) * s[k][1])**2 for k in T if s[k][1] is not None)
    se = math.sqrt(var)
    pub = e["combined"][1]; lo, hi = e["ci95"]
    out[m] = se
    ratios.append((pub/se, m, round(se, 3), pub, round((hi-lo)/3.92, 3)))
ratios.sort()
print("published combined SE / my SE from per-task stderrs: min", ratios[0], "max", ratios[-1])
print("median ratio", st.median(r[0] for r in ratios))
print("published SE vs ci95 width/3.92: max abs diff", max(abs(r[3]-r[4]) for r in ratios))
lb = [r for r in runs if not r.get("ablation") and not r.get("archived") and r["agent"]["model"] != "meta/muse-wonder-full-1.0"]
by = {}
for r in lb: by.setdefault(r["agent"]["model"].split("/")[-1], []).append(r["id"])
print("\nagent: seed SD of combined | mean per-run question SE (published) | ratio")
allsd = []
for a, ids in by.items():
    c = [d["models"][i]["combined"][0] for i in ids]; q = [d["models"][i]["combined"][1] for i in ids]
    sd = st.stdev(c); allsd.append(sd)
    print(f"  {a}: SD {sd:.2f} | q-SE {sum(q)/len(q):.2f} | {sd/(sum(q)/len(q)):.1f}x")
pooled = math.sqrt(sum(x*x for x in allsd)/len(allsd))
print(f"pooled within-agent seed SD {pooled:.2f}; typical q-SE ~0.36 -> ratio {pooled/0.36:.1f}x")
