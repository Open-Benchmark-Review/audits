"""Build task-log.csv: one row per OpenWorldEngineer task, from the per-task reviews and the second pass.

usage: python3 -I task_log.py <audit dir> <data.js>
Reads <audit>/data/task_reviews/*.json and <audit>/data/second_pass/*.json, and the site's data.js for task scores;
writes <audit>/task-log.csv. The decision column is the final call recorded in report.md.
"""
import csv, json, os, statistics as st, sys

AUD, DATA = sys.argv[1], sys.argv[2]
s = open(DATA).read(); i = s.index('window.RWE_DATA = ') + len('window.RWE_DATA = ')
D, _ = json.JSONDecoder().raw_decode(s[i:])
names = {m['id']: m['name'] for m in D['models']}
titles = {t['id']: t['name'] for t in D['tasks']}
area = {t['id']: t['area'] for t in D['tasks']}

second = {f[:-5]: json.load(open(os.path.join(AUD, 'data', 'second_pass', f)))
          for f in os.listdir(os.path.join(AUD, 'data', 'second_pass')) if f.endswith('.json')}
DECISION = {'counts': 'counted', 'does_not_count': 'not counted', 'unclear': 'unclear (not counted)'}

rows = []
for f in sorted(os.listdir(os.path.join(AUD, 'data', 'task_reviews'))):
    d = json.load(open(os.path.join(AUD, 'data', 'task_reviews', f)))
    t, tl = d['task'], d['task_level']
    ranked = sorted(((st.mean(D['results'][m][t]['scores']), m) for m in names), reverse=True)
    v = second.get(t)
    first = tl['epoch_scoring_item']
    decision = DECISION[v['outcome']] if v else ('not counted' if first == 'pass' else first)
    defects = '; '.join(f"{x['type']}{'' if x.get('confirmed') else ' (unconfirmed)'}" for x in tl.get('defects', []))
    rows.append({
        'task': t, 'title': titles.get(t, ''), 'area': area.get(t, ''),
        'winner': names[ranked[0][1]], 'winner_score': f'{ranked[0][0]:.3f}',
        'runner_up': names[ranked[1][1]], 'runner_up_score': f'{ranked[1][0]:.3f}',
        'first_pass': first, 'second_pass': v['outcome'] if v else '', 'decision': decision,
        'issues': defects, 'first_pass_rationale': tl.get('epoch_rationale', ''),
        'second_pass_note': v['note'] if v else '',
        'review_file': f'data/task_reviews/{t}.json', 'notes_file': f'data/task_notes/{t}.md',
        'second_pass_file': f'data/second_pass/{t}.json' if v else '',
    })
w = csv.DictWriter(open(os.path.join(AUD, 'task-log.csv'), 'w', newline=''), fieldnames=list(rows[0]))
w.writeheader(); w.writerows(rows)
print(len(rows), 'tasks;', sum(r['decision'] == 'counted' for r in rows), 'counted;',
      sum(r['decision'].startswith('unclear') for r in rows), 'unclear')
