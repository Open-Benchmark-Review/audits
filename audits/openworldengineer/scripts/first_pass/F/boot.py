import json, random, statistics as st, sys
s = open('site/data.js').read(); i = s.index('window.RWE_DATA = ') + len('window.RWE_DATA = ')
D, _ = json.JSONDecoder().raw_decode(s[i:])
random.seed(1)
for task in sys.argv[1:]:
    sc = {m: res[task]['scores'] for m, res in D['results'].items()}
    top = sorted(sc, key=lambda m: -st.mean(sc[m]))[:4]
    wins = {m: 0 for m in sc}
    N = 4000
    for _ in range(N):
        best = max(sc, key=lambda m: st.mean(random.choices(sc[m], k=len(sc[m]))))
        wins[best] += 1
    print(task, [(m, round(st.mean(sc[m]),3), round(st.stdev(sc[m]),3)) for m in top], {m: round(w/N,3) for m, w in wins.items() if w})
