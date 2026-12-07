# Reconstruct files written by Claude Code tools (Write/Edit/MultiEdit + simple cp) from a trajectory. Prints final candidate.py
import json,sys,re,shlex
def s(x): return x if isinstance(x,str) else json.dumps(x)
p=sys.argv[1]; target=sys.argv[2] if len(sys.argv)>2 else '/app/submission/candidate.py'
d=json.load(open(p)); st=d['trajectory']['steps']
files={}; log=[]
for x in st:
    outs={r.get('source_call_id'):s(r.get('content','')) for r in ((x.get('observation') or {}).get('results') or [])}
    for c in x.get('tool_calls') or []:
        fn=c.get('function_name'); a=c.get('arguments') or {}; o=outs.get(c.get('tool_call_id'),'')
        if 'error' in o[:200].lower() and fn in ('Write','Edit'): 
            if 'tool_use_error' in o or 'EACCES' in o: continue
        if fn=='Write':
            files[a.get('file_path')]=a.get('content','')
            if a.get('file_path')==target: log.append((x['step_id'],'write'))
        elif fn=='Edit':
            f=a.get('file_path'); t=files.get(f)
            if t is None: 
                if f==target: log.append((x['step_id'],'edit-unknown-base'))
                continue
            old,new=a.get('old_string',''),a.get('new_string','')
            if old not in t:
                if f==target: log.append((x['step_id'],'edit-miss'))
                continue
            files[f]=t.replace(old,new) if a.get('replace_all') else t.replace(old,new,1)
            if f==target: log.append((x['step_id'],'edit'))
        elif fn=='Bash':
            cmd=a.get('command','')
            for m in re.finditer(r'\bcp\s+(?:-f\s+)?(\S+)\s+(\S+)',cmd):
                src,dst=m.group(1),m.group(2)
                if src in files and not dst.endswith('/'):
                    files[dst]=files[src]
                    if dst==target: log.append((x['step_id'],'cp '+src))
                elif dst==target: log.append((x['step_id'],'cp-unknown '+src))
        elif fn=='Read' and a.get('file_path')==target and not a.get('offset') and not a.get('limit'):
            # full read: rebuild from cat -n output
            if '\t' in o:
                lines=[]
                ok=True
                for ln in o.split('\n'):
                    m=re.match(r'^\s*(\d+)\t(.*)$',ln)
                    if m: lines.append(m.group(2))
                if lines and len(lines)>5:
                    files[target]='\n'.join(lines)+'\n'; log.append((x['step_id'],'read-sync'))
print('LOG',log[-15:],file=sys.stderr)
print(files.get(target,'<none>'))
