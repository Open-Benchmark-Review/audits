import json,glob,re
from collections import Counter
FR='<FRSI>/'
for f in sorted(glob.glob(FR+'data/tasks/pt-*.json')):
    d=json.load(open(f))
    for x in d['trials']:
        p=FR+'data/traj/'+x['id']+'.json'
        try: blob=open(p).read()
        except OSError: continue
        g=Counter(re.findall(r'NVIDIA (H100[ A-Za-z0-9]*|A100[ A-Za-z0-9-]*)',blob))
        print(x['id'].split('qwen3-4b-')[1], x.get('environment'), x['model'].split('/')[-1], round(x['reward'],3), dict(g.most_common(2)))
