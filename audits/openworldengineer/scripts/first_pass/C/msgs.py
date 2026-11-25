import json,gzip,sys
d=json.load(gzip.open(sys.argv[1])); n=int(sys.argv[2]) if len(sys.argv)>2 else 4; L=int(sys.argv[3]) if len(sys.argv)>3 else 1200
ms=[s for s in d['steps'] if s.get('m')]
for s in ms[-n:]:
    print(f"[{s['n']}] t={s['t']/3600:.2f}h", s['m'][:L].replace('\n',' / '))
