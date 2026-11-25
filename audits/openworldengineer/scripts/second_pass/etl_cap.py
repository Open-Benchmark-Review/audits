import json,gzip,glob,re,sys,collections
OWE=sys.argv[1]
rows={(r['model'],r['att']):r for r in json.load(open(f'{OWE}/review/scratch/verify/etl_rows.json'))}
cap=re.compile(r"(69[,.]?3?8[89]|69 ?k\b|69k|69,?000|step 19|level 19)",re.I)
ctx=re.compile(r"(capped|cap\b|full (credit|score)|max(imum)? (score|reward)|unrewarded|no (extra|additional|more) (credit|score|reward)|score (is )?1\.0|beyond|saturat|ceiling|no point|doesn.t (help|matter)|won.t (help|count))",re.I)
out=collections.defaultdict(list)
for f in sorted(glob.glob(f'{OWE}/traj/streaming-etl-payments/*.json.gz')):
    d=json.load(gzip.open(f))
    for s in d['steps']:
        txt=(s.get('m') or '')+'\n'+(s.get('r') or '')
        for sent in re.split(r'(?<=[.!?\n])\s+',txt):
            if cap.search(sent) and ctx.search(sent):
                out[(d['model'],d['attempt'])].append((s['n'],sent.strip()[:220]))
mods=collections.Counter()
for k,v in sorted(out.items()):
    r=rows[k]; mods[k[0]]+=1
    print(f"== {k[0]} a{k[1]} step={r['k']} reward={r['reward']:.3f} tr={r['task_reward']:.2f}  hits={len(v)}")
    for n,s in v[:3]: print(f"   [{n}] {s}")
print(mods)
