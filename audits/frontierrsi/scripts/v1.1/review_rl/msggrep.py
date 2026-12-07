"""grep agent messages (not tool outputs) for a regex; print trial, step, snippet"""
import json,re,sys,os
rx=re.compile(sys.argv[1],re.I)
W=int(os.environ.get('W','200'))
for p in sys.argv[2:]:
    try: d=json.load(open(p))
    except Exception: continue
    name=os.path.basename(p).replace('.json',''); short=name.split('-qwen')[0][3:]+':'+name.rsplit('-',1)[1]
    for x in (d.get('trajectory') or {}).get('steps') or []:
        if x.get('source')!='agent': continue
        txt=(x.get('message') or '') if isinstance(x.get('message'),str) else json.dumps(x.get('message'))
        for m in rx.finditer(txt):
            print(f"{short} [{x['step_id']}] ...{txt[max(0,m.start()-W):m.end()+W]!r}")
            break
