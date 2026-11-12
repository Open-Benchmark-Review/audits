import json,sys
# usage: msg.py traj.json seq1[,seq2,...|a-b] [maxchars]
tr=json.load(open(sys.argv[1]))['messages']
spec=sys.argv[2]; mx=int(sys.argv[3]) if len(sys.argv)>3 else 4000
want=set()
for part in spec.split(','):
    if '-' in part: a,b=part.split('-'); want|=set(range(int(a),int(b)+1))
    else: want.add(int(part))
for m in tr:
    if m.get('sequence_number') in want:
        c=m['content']
        if m['role']=='assistant':
            calls=(m.get('content_json') or {}).get('tool_calls') or []
            extra=' || CALLS: '+json.dumps([(c2.get('function_name'),c2.get('arguments')) for c2 in calls])
        else: extra=''
        s=str(c)+extra
        print('-----[%s] %s (%d chars)'%(m['sequence_number'],m['role'],len(s)))
        print(s[:mx] + (' ...[TRUNC]...'+s[-mx//3:] if len(s)>mx else ''))
