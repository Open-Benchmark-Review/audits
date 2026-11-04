# usage: python3 -I dump.py viewer.json out.txt [maxout]
import json,sys
v=json.load(open(sys.argv[1])); out=open(sys.argv[2],'w'); M=int(sys.argv[3]) if len(sys.argv)>3 else 1500
def cut(s,m=M):
    s=s if isinstance(s,str) else json.dumps(s)
    return s if len(s)<=m else s[:m]+f' ...[+{len(s)-m}]'
for i,e in enumerate(v['events']):
    t=e['type']
    if t=='codex_item':
        it=e['item']; st=it.get('type')
        if st=='command_execution':
            out.write(f"[{i}] CMD: {cut(it.get('command',''),4000)}\n  -> rc={it.get('exit_code')} {cut(it.get('aggregated_output',''))}\n")
        elif st in('agent_message','reasoning'):
            out.write(f"[{i}] {st.upper()}: {cut(it.get('text',''),3000)}\n")
        elif st=='file_change':
            out.write(f"[{i}] FILE_CHANGE: {cut(it.get('changes',''),3000)}\n")
        else:
            out.write(f"[{i}] {st}: {cut(it,2000)}\n")
    elif t in('assistant','user'):
        c=e.get('blocks') or (e.get('raw') or {}).get('message',{}).get('content')
        if isinstance(c,str): out.write(f"[{i}] {t.upper()} TEXT: {cut(c,20000 if i<5 else 3000)}\n"); continue
        for b in c or []:
            bt=b.get('type')
            if bt=='text': out.write(f"[{i}] {t.upper()} TEXT: {cut(b['text'],20000 if i<5 else 3000)}\n")
            elif bt=='thinking': out.write(f"[{i}] THINK: {cut(b.get('thinking',''),2000)}\n")
            elif bt=='tool_use': out.write(f"[{i}] TOOL_USE {b.get('name')}: {cut(b.get('input'),4000)}\n")
            elif bt=='tool_result':
                cc=b.get('content'); 
                if isinstance(cc,list): cc=' '.join(x.get('text','') for x in cc if isinstance(x,dict))
                out.write(f"[{i}]   RESULT: {cut(cc)}\n")
    elif t=='result':
        out.write(f"[{i}] RESULT_EVENT: {cut(e.get('result') or (e.get('raw') or {}).get('result',''),2000)}\n")
