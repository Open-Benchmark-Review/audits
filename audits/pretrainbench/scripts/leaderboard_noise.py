"""Seed-to-seed spread vs gaps between agents on the PreTrainBench leaderboard.

Reads the site's published data only (no benchmark code is run):
    python3 -I leaderboard_noise.py <runs.json> <benchmarks-v3.json>

Leaderboard runs = runs without "ablation": true, excluding the link-only agent
(meta/muse-wonder-full-1.0, see the site's config.js LINK_ONLY_AGENTS).
"""
import itertools
import json
import math
import statistics as st
import sys

LINK_ONLY = {"meta/muse-wonder-full-1.0"}
W = {"science": .3, "code": .3, "encyclopedia": .2, "news": .1, "fiction": .1}


def load(runs_path, bench_path):
    runs = json.load(open(runs_path))
    bench = json.load(open(bench_path))["models"]
    agents = {}
    for r in runs:
        if r.get("ablation") or r["agent"]["model"] in LINK_ONLY:
            continue
        b = bench[r["id"]]
        bpb = sum(W[k] * v for k, v in r["score"]["domains"].items())
        agents.setdefault(r["agent"]["model"], []).append(
            dict(id=r["id"], seed=r["seed"], score=b["combined"][0], qse=b["combined"][1], bpb=bpb))
    return agents


def welch(a, b):
    ma, mb = st.mean(a), st.mean(b)
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    t = (ma - mb) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return t, df


def t_sf(t, df):
    """Two-sided p for Student t via numerical integration (no scipy)."""
    f = lambda x: (1 + x * x / df) ** (-(df + 1) / 2)
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    n, hi = 20000, abs(t)
    h = hi / n
    area = sum(f((i + .5) * h) for i in range(n)) * h * c
    return 2 * (0.5 - area)


def perm_p(a, b):
    """Exact one-sided permutation p that mean(a) - mean(b) is at least as large as observed."""
    obs = st.mean(a) - st.mean(b)
    pool = a + b
    k = len(a)
    hits = tot = 0
    for idx in itertools.combinations(range(len(pool)), k):
        x = [pool[i] for i in idx]
        y = [pool[i] for i in range(len(pool)) if i not in idx]
        tot += 1
        hits += st.mean(x) - st.mean(y) >= obs - 1e-12
    return hits / tot, hits, tot


def main():
    agents = load(sys.argv[1], sys.argv[2])
    rows = []
    for m, rs in agents.items():
        s = [r["score"] for r in sorted(rs, key=lambda r: r["seed"])]
        b = [r["bpb"] for r in sorted(rs, key=lambda r: r["seed"])]
        rows.append(dict(model=m, n=len(s), scores=s, mean=st.mean(s), sd=st.stdev(s),
                         se=st.stdev(s) / math.sqrt(len(s)), qse=st.mean(r["qse"] for r in rs),
                         bpb=b, bpb_mean=st.mean(b), bpb_sd=st.stdev(b)))
    rows.sort(key=lambda r: -r["mean"])
    print("Benchmarks (combined few-shot score), leaderboard order")
    print(f"{'rank':<5}{'agent':<28}{'seeds':<22}{'mean':>6}{'sd':>6}{'se':>6}{'q-se':>6}   BPB mean (sd)")
    for i, r in enumerate(rows, 1):
        print(f"{i:<5}{r['model']:<28}{' '.join(f'{x:5.1f}' for x in r['scores']):<22}{r['mean']:6.2f}{r['sd']:6.2f}"
              f"{r['se']:6.2f}{r['qse']:6.2f}   {r['bpb_mean']:.4f} ({r['bpb_sd']:.4f})")
    pooled_sd = math.sqrt(st.mean(r["sd"] ** 2 for r in rows))
    print(f"\nPooled seed-to-seed SD across agents: {pooled_sd:.2f} points; mean question-sampling SE per run:"
          f" {st.mean(r['qse'] for r in rows):.2f}")
    print("\nAdjacent gaps (Welch t on 3 seeds each; exact one-sided permutation p over the 20 splits)")
    sep = 0
    for a, b in zip(rows, rows[1:]):
        t, df = welch(a["scores"], b["scores"])
        p2 = t_sf(t, df)
        pp, hits, tot = perm_p(a["scores"], b["scores"])
        sep += p2 < .05
        print(f"  {a['model']:<28} - {b['model']:<28} gap {a['mean'] - b['mean']:5.2f}  t={t:5.2f} df={df:4.1f}"
              f" p2={p2:.3f}  perm p={pp:.2f} ({hits}/{tot})")
    print(f"  {sep} of {len(rows) - 1} adjacent gaps have Welch p < 0.05")

    top, second = rows[0], rows[1]
    print(f"\nTop pair: {top['model']} {top['scores']} vs {second['model']} {second['scores']}")
    beats = sum(x > y for x in top["scores"] for y in second["scores"])
    print(f"  seed pairs where #1 beats #2: {beats}/9")
    print("  smallest permutation p possible with 3 vs 3 seeds (one-sided): 1/20 = 0.05")

    print("\nRanking by test BPB (weighted 30/30/20/10/10; lower is better)")
    for i, r in enumerate(sorted(rows, key=lambda r: r["bpb_mean"]), 1):
        print(f"  {i:>2} {r['model']:<28} {r['bpb_mean']:.4f}  seeds {' '.join(f'{x:.4f}' for x in r['bpb'])}")
    by_bpb = sorted(rows, key=lambda r: r["bpb_mean"])
    print("\nAdjacent BPB gaps (Welch)")
    for a, b in zip(by_bpb, by_bpb[1:]):
        t, df = welch(b["bpb"], a["bpb"])
        print(f"  {a['model']:<28} - {b['model']:<28} gap {b['bpb_mean'] - a['bpb_mean']:.4f}  t={t:5.2f}"
              f" p2={t_sf(t, df):.3f}")


if __name__ == "__main__":
    main()
