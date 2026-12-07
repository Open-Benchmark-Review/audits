import json,sys
d=json.load(open(sys.argv[1])); pat=sys.argv[2] if len(sys.argv)>2 else 'candidate.py'
for x in d['trajectory']['steps']:
    for c in x.get('tool_calls') or []:
        a=c.get('arguments') or {}
        s=json.dumps(a)
        if pat in s and c.get('function_name') in ('write_file','edit_file','Write','Edit','apply_patch','replace_file_content','write_to_file','multi_replace_file_content','MultiEdit'):
            print(x['step_id'], c.get('function_name'), len(s), list(a.keys()))
