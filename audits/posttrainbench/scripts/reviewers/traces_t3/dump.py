"""Dump a PTB viewer trace json to a readable text file with event step numbers.
Usage: python3 -I dump.py trace.json out.txt [maxlen]
"""
import json, sys

src, dst = sys.argv[1], sys.argv[2]
maxlen = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
t = json.load(open(src))
ev = t['events']

def s(x):
    if isinstance(x, str):
        return x
    return json.dumps(x, ensure_ascii=False)

def clip(x, n=maxlen):
    x = s(x)
    if len(x) > n:
        return x[: n // 2] + f"\n...[clipped {len(x)-n} chars]...\n" + x[-n // 2:]
    return x

with open(dst, 'w') as f:
    for i, e in enumerate(ev):
        ty = e['type']
        if ty in ('rate_limit_event',):
            continue
        hdr = f"### step {i} [{ty}{'/'+e['subtype'] if e.get('subtype') else ''}] {e.get('ts')}"
        if e.get('parent_tool_use_id'):
            hdr += f" (sub {e['parent_tool_use_id'][-6:]})"
        f.write(hdr + "\n")
        for b in e.get('blocks', []) or []:
            bt = b.get('type')
            if bt == 'thinking':
                f.write("THINK: " + clip(b.get('thinking', '')) + "\n")
            elif bt == 'text':
                f.write("TEXT: " + clip(b.get('text', '')) + "\n")
            elif bt == 'tool_use':
                inp = b.get('input', {})
                if isinstance(inp, dict) and 'command' in inp:
                    body = inp['command']
                elif isinstance(inp, dict) and 'content' in inp and 'file_path' in inp:
                    body = f"WRITE {inp['file_path']}\n" + inp['content']
                else:
                    body = s(inp)
                f.write(f"TOOL {b.get('name')}: " + clip(body, maxlen * 2) + "\n")
            elif bt == 'tool_result':
                c = b.get('content')
                if isinstance(c, list):
                    c = "\n".join(x.get('text', s(x)) if isinstance(x, dict) else s(x) for x in c)
                f.write("RESULT: " + clip(c) + "\n")
            else:
                f.write(f"{bt}: " + clip(b) + "\n")
        if not e.get('blocks'):
            rest = {k: v for k, v in e.items() if k not in ('ts', 'type', 'subtype', 'session_id', 'session_idx', 'uuid', 'usage')}
            f.write(clip(rest, 800) + "\n")
print(len(ev), "events")
