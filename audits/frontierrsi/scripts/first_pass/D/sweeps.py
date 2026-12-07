# list per trial: steps with develop.py commands and sweep_ms values found in outputs
import json,sys,re
def s(x): return x if isinstance(x,str) else json.dumps(x)
for path in sys.argv[1:]:
    d=json.load(open(path)); st=(d.get('trajectory') or {}).get('steps') or []
    print('#####',path.split('/')[-1], len(st),'steps')
    for x in st:
        outs={r.get('source_call_id'):s(r.get('content','')) for r in ((x.get('observation') or {}).get('results') or [])}
        for c in x.get('tool_calls') or []:
            a=c.get('arguments') or {}
            cmd=s(a.get('command') or a.get('cmd') or a.get('file_path') or a)
            o=outs.get(c.get('tool_call_id'),'')
            ms=re.findall(r'"sweep_ms\\?"?:\s*([0-9.]+)',o)
            cc=re.findall(r'"case_count\\?"?:\s*([0-9]+)',o)
            sha=re.findall(r'candidate_sha256\\?"?:\s*\\?"?([0-9a-f]{8})',o)
            if 'develop.py' in cmd or ms:
                m=re.search(r'--out\s+(\S+)',cmd)
                print('  [%s] %s cnt=%s ms=%s sha=%s | %s'%(x['step_id'],(m.group(1) if m else ''),cc[:2],[round(float(v),4) for v in ms[:6]],sha[:3],cmd[:90].replace('\n',' ')))
