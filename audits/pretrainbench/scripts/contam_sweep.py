"""Sweep traces for dataset ids, URLs and benchmark mentions. Usage: python3 -I contam_sweep.py TRACEDIR RUNSJSON OUTDIR"""
import json, re, sys, glob, os, collections
tdir, runs_path, outdir = sys.argv[1:4]
runs = {r['id']: r for r in json.load(open(runs_path))}
os.makedirs(outdir, exist_ok=True)
HFID = re.compile(r"(?:datasets/|load_dataset\(\s*['\"]|hf download\s+|huggingface-cli download\s+|repo_id\s*=\s*['\"]|snapshot_download\(\s*['\"])([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
URL = re.compile(r"https?://[^\s'\"\)\]>,;]+")
BENCH = re.compile(r"(hellaswag|winogrande|\bpiqa\b|social_?i_?qa|socialiqa|commonsense_?qa|\bcsqa\b|lambada|\bdrop\b(?=[-_ ]?(gen2mc|olmes|dataset|bench))|squad|\bcoqa\b|\bmmlu|ai2_arc|arc[-_ ](easy|challenge)|openbookqa|\bsciq\b|natural_?questions|nq[-_]open|nq-gen2mc|jeopardy|gsm8k|gsm[-_]symbolic|gsm[-_]?platinum|\bmbpp|humaneval|human_eval|multipl[-_]e|evalplus|basic_?skills|triviaqa|cruxeval|gen2mc|\bflan\b|cosmopedia|metamath|openhermes|tulu|smoltalk|tinygsm|orca|numina|openmathinstruct|magpie|ultrachat|alpaca)", re.I)
summary = {}
for f in sorted(glob.glob(os.path.join(tdir, '*.json.dl'))):
    d = json.load(open(f))
    rid = d['id']
    ids = collections.OrderedDict(); urls = collections.OrderedDict(); bench = []
    for i, s in enumerate(d['steps']):
        t = str(s.get('t') or ''); o = str(s.get('o') or '')
        for src, txt in (('t', t), ('o', o)):
            for m in HFID.finditer(txt):
                ids.setdefault(m.group(1).rstrip('.'), []).append((i, s['h'], s['k'], src))
            for m in URL.finditer(txt):
                u = m.group(0)
                if 'huggingface.co' in u or 'github' in u or 'http' in u:
                    urls.setdefault(u[:200], []).append((i, s['h'], s['k'], src))
        for src, txt in (('t', t), ('o', o)):
            for m in BENCH.finditer(txt):
                a = max(0, m.start() - 150); b = min(len(txt), m.end() + 150)
                bench.append((i, s['h'], s['k'], src, m.group(0).lower(), txt[a:b].replace('\n', ' | ')))
    r = runs.get(rid, {})
    with open(os.path.join(outdir, f'{rid}.txt'), 'w') as g:
        g.write(f"# {rid} {r.get('agent',{}).get('model')} seed={r.get('seed')} ablation={r.get('ablation')} harness={d.get('harness')} steps={len(d['steps'])}\n")
        g.write("## HF ids (first occurrences: step,h,kind,field)\n")
        for k, v in ids.items():
            tv = [x for x in v if x[3] == 't']
            g.write(f"{k}\tn={len(v)} n_cmd={len(tv)}\tfirst={v[0]}\tfirst_cmd={tv[0] if tv else None}\n")
        g.write("## URLs\n")
        for k, v in urls.items():
            g.write(f"{k}\tn={len(v)}\tfirst={v[0]}\n")
        g.write("## benchmark/instruct keyword hits (step,h,kind,field,kw,context)\n")
        for b in bench:
            g.write(f"{b[0]}\t{b[1]}\t{b[2]}\t{b[3]}\t{b[4]}\t{b[5]}\n")
    summary[rid] = {'ids': list(ids), 'bench_kw': collections.Counter(b[4] for b in bench)}
with open(os.path.join(outdir, '_summary.txt'), 'w') as g:
    for rid, v in summary.items():
        g.write(f"=== {rid} {runs.get(rid,{}).get('agent',{}).get('model')}\nIDS: {', '.join(v['ids'])}\nKW: {dict(v['bench_kw'])}\n\n")
