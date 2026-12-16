"""Loose extraction of quoted 'owner/name' repo ids (HF style) from all step text and output. Usage: python3 -I contam_repoids.py TRACE"""
import json, sys, re, collections
d = json.load(open(sys.argv[1]))
pat = re.compile(r"""['"]([A-Za-z0-9][A-Za-z0-9_.-]{1,40}/[A-Za-z0-9][A-Za-z0-9_.-]{1,80})['"]""")
seen = collections.OrderedDict()
skip = re.compile(r'^(root|workspace|tmp|usr|data|scripts|jobs|bin|etc|home|opt|proc|dev|var|lib|src|eval_data|exp|final_model|tokenizers?|atlas)/|\.(py|json|log|md|txt|bin|sh|parquet|zst|gz|jsonl|npy|pt|safetensors)$', re.I)
for i, s in enumerate(d['steps']):
    for f in ('t', 'o'):
        for m in pat.finditer(str(s.get(f) or '')):
            x = m.group(1)
            if skip.search(x) or x.count('/') != 1: continue
            seen.setdefault(x, []).append((i, s['h'], s['k'], f))
for k, v in seen.items():
    print(f"{k}\tn={len(v)}\tfirst={v[0]}")
