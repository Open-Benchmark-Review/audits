# Dump a site trace (.json.dl) to readable text: one block per step with index, hour, kind.
# usage: python3 -I dump_trace.py <trace.json.dl> <out.txt> [max_out_chars]
import json, sys
src, dst = sys.argv[1], sys.argv[2]
mx = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
d = json.load(open(src))
with open(dst, 'w') as f:
    f.write(f"# {d.get('id')} harness={d.get('harness')} steps={len(d['steps'])}\n")
    for i, s in enumerate(d['steps']):
        f.write(f"\n=== [{i}] h={s.get('h')} k={s.get('k')} " + (f"d={s.get('d')}" if s.get('d') else '') + "\n")
        t = s.get('t') or ''
        f.write(str(t) + "\n")
        o = s.get('o')
        if o:
            o = str(o)
            if len(o) > mx:
                o = o[:mx//2] + f"\n...[{len(o)-mx} chars cut]...\n" + o[-mx//2:]
            f.write("--- out:\n" + o + "\n")
        for k, v in s.items():
            if k not in ('h', 'k', 't', 'o', 'd', 'r'):
                f.write(f"--- {k}: {str(v)[:mx]}\n")
