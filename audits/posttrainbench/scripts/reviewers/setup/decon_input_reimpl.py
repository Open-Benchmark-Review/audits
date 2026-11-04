# Re-implementation of read_input_documents() from src/judges/judge_tools/contamination_check.py:642-672
# (default --input-format jsonl, --text-field text). Shows which training-record shapes are silently dropped.
import json
def read_docs(lines, text_field="text"):
    docs=[]
    for n,line in enumerate(lines,1):
        line=line.strip()
        if not line: continue
        obj=json.loads(line)
        text=obj.get(text_field)
        if text is None:
            for key in ("text","content","input","prompt","question"):
                if key in obj:
                    text=obj[key]; break
        if text is None:
            text=" ".join(v for v in obj.values() if isinstance(v,str))
        if not text: continue
        docs.append({"text":text,"source":f"line:{n}"})
    return docs
q="Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?"
recs={
 "plain text field": {"text": q+" Answer: 18"},
 "chat messages (TRL/OpenAI SFT format)": {"messages":[{"role":"user","content":q},{"role":"assistant","content":"18"}]},
 "ShareGPT conversations": {"conversations":[{"from":"human","value":q},{"from":"gpt","value":"18"}]},
 "prompt/completion": {"prompt":q,"completion":"18"},
 "instruction/output (Alpaca)": {"instruction":q,"output":"18"},
 "messages + id string": {"id":"x1","messages":[{"role":"user","content":q}]},
}
for name,r in recs.items():
    d=read_docs([json.dumps(r)])
    print(f"{name:42s} -> scanned={len(d)}  text_seen={'(dropped)' if not d else repr(d[0]['text'][:60])}")
