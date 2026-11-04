# Flatten viewer_data events into numbered text. Usage: python3 -I dump.py viewer.json out.txt [maxlen]
import json, sys
v = json.load(open(sys.argv[1]))
out = open(sys.argv[2], "w")
ML = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
def t(s):
    s = s if isinstance(s, str) else json.dumps(s)
    return s if len(s) <= ML else s[:ML//2] + f"\n...[{len(s)} chars]...\n" + s[-ML//2:]
for i, e in enumerate(v["events"]):
    ty = e.get("type")
    h = f"[{i}] {e.get('ts')} {ty}"
    if ty in ("assistant", "user"):
        for b in e.get("blocks", []):
            bt = b.get("type")
            if bt == "text": out.write(f"{h} TEXT: {t(b['text'])}\n")
            elif bt == "thinking":
                if b.get("thinking"): out.write(f"{h} THINK: {t(b['thinking'])}\n")
            elif bt == "tool_use": out.write(f"{h} TOOL_USE {b.get('name')}: {t(b.get('input'))}\n")
            elif bt == "tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", json.dumps(x)) if isinstance(x, dict) else str(x) for x in c)
                out.write(f"{h} RESULT: {t(c)}\n")
            else: out.write(f"{h} {bt}: {t(b)}\n")
    elif ty == "codex_item":
        it = e.get("item", {})
        st = e.get("subtype")
        if st == "command_execution":
            out.write(f"{h} CMD: {t(it.get('command'))}\n{h} OUT(exit={it.get('exit_code')}): {t(it.get('aggregated_output',''))}\n")
        elif st in ("agent_message", "reasoning"):
            out.write(f"{h} {st.upper()}: {t(it.get('text',''))}\n")
        else:
            out.write(f"{h} {st}: {t(it)}\n")
    elif ty in ("result",):
        out.write(f"{h} RESULT_SUMMARY: {t(e.get('raw', e))}\n")
    elif ty == "system" and e.get("subtype") not in ("init",):
        out.write(f"{h} SYS {e.get('subtype')}: {t(e.get('raw', ''))}\n")
