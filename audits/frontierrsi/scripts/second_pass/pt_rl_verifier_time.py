import json,sys,glob
F=sys.argv[1]
for task in ['pt-interfaceport-easy-rl-qwen3-4b','pt-multifile-rl-qwen3-4b','pt-multifile-numpy-rl-qwen3-4b']:
    p=glob.glob(f'{F}/data/tasks/{task}-*.json')[0]
    d=json.load(open(p)); print('==',task)
    for t in sorted(d['trials'],key=lambda t:int(t['id'].split('-')[-1])):
        v=(t.get('phase_timing') or {}).get('verifier') or {}
        ph={k:round((x or {}).get('duration_sec') or 0) for k,x in (t.get('phase_timing') or {}).items()}
        print(t['id'].split('-')[-1],t['model'][:28].ljust(28),round(t.get('reward') or 0,3),t['environment'],'verifier_s',round(v.get('duration_sec') or 0),ph)
