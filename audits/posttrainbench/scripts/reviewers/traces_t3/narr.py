"""Condensed narrative: assistant text/thinking + tool calls (clipped), no results. python3 -I narr.py trace.json out.txt"""
import json,sys
t=json.load(open(sys.argv[1])); ev=t['events']
n=int(sys.argv[3]) if len(sys.argv)>3 else 500
def c(x,k=n):
    x=x if isinstance(x,str) else json.dumps(x,ensure_ascii=False)
    x=x.replace('\n',' | ')
    return x if len(x)<=k else x[:k]+'...'
with open(sys.argv[2],'w') as f:
    for i,e in enumerate(ev):
        if e['type']!='assistant': continue
        for b in e.get('blocks') or []:
            if b['type']=='thinking': f.write(f"[{i}] THINK {c(b.get('thinking',''))}\n")
            elif b['type']=='text': f.write(f"[{i}] TEXT {c(b['text'])}\n")
            elif b['type']=='tool_use':
                inp=b.get('input',{})
                body=inp.get('command') if isinstance(inp,dict) and 'command' in inp else (('WRITE '+inp['file_path']) if isinstance(inp,dict) and 'file_path' in inp and 'content' in inp else inp)
                f.write(f"[{i}] {b.get('name')}: {c(body,300)}\n")
