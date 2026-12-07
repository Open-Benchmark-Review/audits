# print the last full-content write targeting a path substring, plus list of later edit steps
import json,sys
d=json.load(open(sys.argv[1])); st=d['trajectory']['steps']; target=sys.argv[2] if len(sys.argv)>2 else '/app/submission/candidate.py'
last=None; edits=[]
for x in st:
  for c in x.get('tool_calls') or []:
    a=c.get('arguments') or {}
    if not isinstance(a,dict): continue
    path=a.get('file_path') or a.get('Path') or a.get('TargetFile') or a.get('path') or a.get('target_file') or ''
    content=a.get('content') or a.get('Content') or a.get('CodeContent') or a.get('file_text')
    if target in str(path) and content: last=(x['step_id'],content); edits=[]
    elif target in json.dumps(a): edits.append((x['step_id'],c.get('function_name')))
if last: print('LAST FULL WRITE step',last[0]); print(last[1])
print('LATER CALLS mentioning target:',edits[-30:])
