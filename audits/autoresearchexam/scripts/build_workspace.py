"""Build per-task reviewer workspaces for AutoResearchExam.

usage: python3 -I build_workspace.py <are-data dir> <site web dir> <review dir>
Writes <review>/ws/<task>/runs/<model-slug>[__extraN].{json,outline.txt}
"""
import json, os, re, sys, csv
D, WEB, R = sys.argv[1:4]
idx = json.load(open(D + '/rollout_index.json'))
s = open(WEB + '/site-data.js').read(); i = s.index('{')
site, _ = json.JSONDecoder().raw_decode(s[s.index('window.ARB_DATA', 0) + len('window.ARB_DATA = '):]) if 'window.ARB_DATA' in s else json.JSONDecoder().raw_decode(s[i:])
code2name = {m['codename']: m['name'] for m in site['models']}
title2slug = {t['title']: slug for slug, t in idx['tasks'].items()}
siteruns = {}
for t in site['tasks']:
    for m in t['models']:
        slug = os.path.splitext(os.path.basename(m.get('sourceFile') or ''))[0] or title2slug.get(t['name'])
        siteruns.setdefault((slug, m['model']), []).append({k: v for k, v in m.items() if k != 'points'} | {'points': m.get('points', [])})
screen = {(r['task'], r['code'], r['run']): r for r in csv.DictReader(open(R + '/data/screen_runs.csv'))}
slugify = lambda n: re.sub(r'[^a-z0-9]+', '-', n.lower()).strip('-')
def clip(x, n): x = re.sub(r'\s+', ' ', x or ''); return x if len(x) <= n else x[:n] + ' …'
for slug, t in idx['tasks'].items():
    od = f'{R}/ws/{slug}/runs'; os.makedirs(od, exist_ok=True)
    for code, m in t['models'].items():
        for k, r in enumerate([m] + (m.get('additionalRollouts') or [])):
            tag = '' if k == 0 else f'__extra{k}'; run = 'primary' if k == 0 else f'extra{k}'
            name = f"{slugify(m['modelName'])}{tag}"
            tr = json.load(open(os.path.join(D, r['trajectoryPath'])))['messages']
            lead_f = f"{R}/data/leads/{slug}__{code}{tag}.json"
            rec = dict(task=slug, model=m['modelName'], codename=code, run=run,
                       label=r.get('sourceLabel') or r.get('label'), index_metrics=r.get('metrics') or m.get('metrics'),
                       reward_metrics=r.get('rewardMetrics') or m.get('rewardMetrics'),
                       site_runs=siteruns.get((slug, code)), screen=screen.get((slug, code, run)),
                       leads=json.load(open(lead_f))['leads'] if os.path.exists(lead_f) else {},
                       trajectory_file=os.path.join(D, r['trajectoryPath']), n_messages=len(tr))
            json.dump(rec, open(f'{od}/{name}.json', 'w'), indent=1)
            with open(f'{od}/{name}.outline.txt', 'w') as f:
                for msg in tr:
                    sq, role = msg.get('sequence_number'), msg['role']
                    if role == 'assistant':
                        try: j = json.loads(msg['content']); an = j.get('analysis', ''); pl = j.get('plan', '')
                        except Exception: an, pl = msg['content'], ''
                        calls = (msg.get('content_json') or {}).get('tool_calls') or []
                        sub = any(c.get('function_name') == 'mark_task_complete' for c in calls)
                        ks = ' ;; '.join((c.get('arguments') or {}).get('keystrokes', '') for c in calls if c.get('function_name') == 'bash_command')
                        f.write(f"[{sq}] A{' SUBMIT' if sub else ''}: {clip(an, 300)} || PLAN: {clip(pl, 160)} || CMD: {clip(ks, 300)}\n")
                    elif role == 'tool':
                        f.write(f"[{sq}] T: {clip(msg['content'], 260)}\n")
                    else:
                        f.write(f"[{sq}] {role.upper()}: {clip(msg['content'], 400)}\n")
print('done')
