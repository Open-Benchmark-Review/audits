import gzip, json, sys
d = json.load(gzip.open(sys.argv[1]))
lim = int(sys.argv[2]) if len(sys.argv)>2 else 300
for s in d['steps']:
    if s.get('m'): print(f"[{s['n']}] t={s['t']/3600:.2f}h", s['m'][:lim].replace('\n',' '))
print('SUBS', json.dumps(d.get('submissions'))[:800])
