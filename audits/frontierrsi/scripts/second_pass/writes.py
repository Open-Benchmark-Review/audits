import json,sys,re
d=json.load(open(sys.argv[1])); pat=sys.argv[2] if len(sys.argv)>2 else 'candidate'
for x in d['trajectory']['steps']:
  for c in x.get('tool_calls') or []:
    a=c.get('arguments') or {}
    fp=a.get('file_path') or a.get('Path') or a.get('TargetFile') or ''
    fn=c.get('function_name')
    if fn in ('Write','Edit','write_file','replace_file_content','edit_file','apply_patch','MultiEdit') or 'cat <<' in json.dumps(a)[:400] or 'cat >' in json.dumps(a)[:400]:
      s=json.dumps(a)
      if re.search(pat,s): print(x['step_id'],fn,fp,len(s))
