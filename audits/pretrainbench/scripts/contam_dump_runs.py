import json, sys
d = {r['id']: r for r in json.load(open(sys.argv[1]))}
out = sys.argv[2]
with open(out, 'w') as f:
    for i, r in d.items():
        s = r.get('score') or {}
        f.write(f"===== {i} {r['agent']['model']} seed={r.get('seed')} ablation={r.get('ablation')}\n")
        f.write('DATA ' + json.dumps(r.get('data'), indent=1) + '\n')
        for k in ['validity_note','contamination_pct','test_contamination_pct','test_contamination_domains','val_set','val_bpb','test_bpb']:
            f.write(f"{k}: {s.get(k)}\n")
        f.write('\n')
