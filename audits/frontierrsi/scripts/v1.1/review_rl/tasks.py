import json,sys
sys.path.insert(0,sys.argv[2])
from load import load
d=load(sys.argv[1])
for t in d['tasks']:
    if '-rl-' not in t['id'] and 'rl' not in t['id']: continue
    print('==',t['id'],{k:t[k] for k in t if k not in('models','summary','desc')})
    print(json.dumps(t['summary'])[:1500])
    for m in t['models']:
        print(' ',m['model'],m['avg'],json.dumps(m['trials']))
