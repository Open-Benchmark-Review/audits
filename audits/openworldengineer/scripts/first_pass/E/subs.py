import gzip, json, sys
d = json.load(gzip.open(sys.argv[1]))
print(d['model'], d['attempt'], d.get('reward'), d.get('ended_by'), 'agent_h=%.2f'%(d.get('agent_sec',0)/3600))
for s in (d.get('submissions') or [])[-4:]: print('   sub', s['n'], round(s['t']/3600,2), s.get('desc','')[:200])
ms=[s['m'] for s in d['steps'] if s.get('m') and not s['m'].startswith(('Provider','[Context','Context'))]
if ms: print('   last msg:', ms[-1][:500].replace('\n',' '))
