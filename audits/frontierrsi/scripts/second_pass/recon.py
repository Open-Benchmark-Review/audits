import json,sys
d=json.load(open(sys.argv[1])); target=sys.argv[2]; out=sys.argv[3]
src=None; fails=0
for x in d['trajectory']['steps']:
  for c in x.get('tool_calls') or []:
    a=c.get('arguments') or {}; fn=c.get('function_name')
    if a.get('file_path')!=target: continue
    if fn=='Write': src=a['content']
    elif fn=='Edit' and src is not None:
      o,n=a['old_string'],a['new_string']
      if o not in src: fails+=1; print('MISS at',x['step_id']); continue
      src=src.replace(o,n) if a.get('replace_all') else src.replace(o,n,1)
open(out,'w').write(src); print('fails',fails,'len',len(src))
