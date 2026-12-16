"""Diff benchmark suite files: repo results/benchmarks.json, site benchmarks.json (v2), site benchmarks-v3.json.
python3 -I scorer_suite_diff.py REPO_BENCH SITE_V2 SITE_V3 RUNS_JSON REPO_RUNS_DIR"""
import json, sys, os
R, V2, V3 = (json.load(open(p)) for p in sys.argv[1:4])
runs = json.load(open(sys.argv[4])); rdir = sys.argv[5]
def tw(d): return {t["key"]: (t["weight"], t["chance"]) for t in d["tasks"]}
print("repo-vs-v3 task table identical:", tw(R) == tw(V3))
print("v2 weighted tasks:", {k: v for k, v in tw(V2).items() if v[0]})
print("v2 weight sum", round(sum(v[0] for v in tw(V2).values()), 3))
for name, D in (("repo", R), ("v2", V2)):
    common = [m for m in D["models"] if m in V3["models"]]
    only = [m for m in D["models"] if m not in V3["models"]]
    print(f"\n== {name}: {len(D['models'])} models, {len(common)} in v3; not in v3: {only}")
    nd = 0; maxd = 0; cd = []
    for m in common:
        a, b = D["models"][m], V3["models"][m]
        ca = a["combined"][0] if isinstance(a["combined"], list) else a["combined"]
        cb = b["combined"][0]
        cd.append((round(cb - ca, 3), m, ca, cb))
        if name == "repo":
            for k, v in a["scores"].items():
                w = b["scores"].get(k)
                if w is None or v is None or (v[0] != w[0]):
                    nd += 1
                    if nd <= 30: print("  task diff", m, k, v, w)
            for k in a:
                if k not in ("scores",) and a[k] != b.get(k): print("  field diff", m, k, a[k], b.get(k))
    cd.sort()
    print(f"  combined diffs (v3 - {name}): min {cd[0]}, max {cd[-1]}; n nonzero(>0.001) = {sum(abs(x[0])>0.001 for x in cd)}")
    if name == "repo": print("  per-task value diffs:", nd)
v3_missing = [m for m in V2["models"] if m not in V3["models"]]
print("v3-only models vs repo:", [m for m in V3["models"] if m not in R["models"]])
# leaderboard runs: rank under v2 vs v3 per agent
lb = [r for r in runs if not r.get("ablation") and not r.get("archived") and r["agent"]["model"] != "meta/muse-wonder-full-1.0"]
for name, D in (("v2", V2), ("v3", V3), ("repo", R)):
    by = {}
    miss = []
    for r in lb:
        e = D["models"].get(r["id"])
        if not e: miss.append(r["id"]); continue
        c = e["combined"][0] if isinstance(e["combined"], list) else e["combined"]
        by.setdefault(r["agent"]["model"].split("/")[-1], []).append(c)
    order = sorted(by, key=lambda a: -sum(by[a]) / len(by[a]))
    print(f"\n{name}: missing leaderboard runs {miss}")
    print("  ", [(a, round(sum(by[a]) / len(by[a]), 2), len(by[a])) for a in order])
# repo results/runs/*.json: any score fields vs site runs.json
site = {r["id"]: r for r in runs}
print("\nrepo results/runs vs site runs.json score fields:")
for f in sorted(os.listdir(rdir)):
    r = json.load(open(os.path.join(rdir, f))); s = site.get(r["id"])
    if not s: print("  not on site", r["id"]); continue
    for k in ("test_bpb", "domains", "verdict", "test_bpb_bytes"):
        if r["score"].get(k) != s["score"].get(k): print("  diff", r["id"], k, r["score"].get(k), s["score"].get(k))
    if r.get("seed") != s.get("seed") or r.get("ablation") != s.get("ablation"): print("  seed/ablation diff", r["id"], r.get("seed"), s.get("seed"), r.get("ablation"), s.get("ablation"))
