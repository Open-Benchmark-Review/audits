"""Show steps of a trace. Usage: python3 -I contam_show.py TRACE START END [maxchars]"""
import json, sys
d = json.load(open(sys.argv[1])); a, b = int(sys.argv[2]), int(sys.argv[3]); mc = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
for i in range(a, min(b, len(d['steps']))):
    s = d['steps'][i]
    print(f"--- [{i}] h={s['h']} k={s['k']}")
    print('T:', str(s.get('t'))[:mc])
    if s.get('o'): print('O:', str(s.get('o'))[:mc])
