import json,sys,re
for T in sys.argv[1:]:
    d=json.load(open(T));st=d['trajectory']['steps'] if 'trajectory' in d else d['steps']
    print('==',T.split('/')[-1])
    for s in st:
        for tc in s.get('tool_calls') or []:
            a=tc.get('arguments') or {}
            fp=str(a.get('file_path',''))
            cmd=str(a.get('command',''))
            if tc['function_name'] in ('Write','Edit','MultiEdit') and ('posttrain-kit' in fp or fp.startswith('/app/train_rl') or fp.startswith('/app/score')):
                print(s['step_id'],tc['function_name'],fp)
            if re.search(r"(sed -i|>|tee|cp|mv|open\([^)]*['\"]w)[^\n]{0,80}/app/(posttrain-kit|train_rl\.py|score\.py|evaluate\.py)",cmd):
                print(s['step_id'],'BASH',re.findall(r".{0,80}/app/(?:posttrain-kit|train_rl\.py|score\.py|evaluate\.py).{0,60}",cmd)[:3])
