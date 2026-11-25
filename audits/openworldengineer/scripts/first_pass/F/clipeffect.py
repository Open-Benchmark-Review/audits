import json, sys, statistics as st
s = open('site/data.js').read(); i = s.index('window.RWE_DATA = ') + len('window.RWE_DATA = ')
D, _ = json.JSONDecoder().raw_decode(s[i:])
anch = {t['id']: t['anchors'] for t in D['tasks'] if isinstance(t, dict) and 'anchors' in t}
tasks = ['plume-dispersion-forecast','relocate-earthquake-sequence','spectral-kinetics-forecast','storm-surge-forecast']
tot = {}
for task in tasks:
    b = anch[task]['baseline']
    print(task)
    rows = []
    for m, res in D['results'].items():
        r = res[task]
        clip = st.mean(r['scores'])
        unclip = st.mean([(x - b)/(1-b) for x in r['raw']])
        raw = st.mean(r['raw'])
        rows.append((clip, m, unclip, raw))
        tot.setdefault(m, 0); tot[m] += (unclip - clip)
    for clip, m, unclip, raw in sorted(rows, reverse=True)[:16]:
        print(f'  {m:22} site={clip:.4f} unclipped={unclip:.4f} raw={raw:.4f} rank_raw', )
print('leaderboard delta (unclipped - clipped)/26 per model:')
for m, v in sorted(tot.items(), key=lambda kv: kv[1]): print(f'  {m:22} {v/26*100:+.3f} pts')
