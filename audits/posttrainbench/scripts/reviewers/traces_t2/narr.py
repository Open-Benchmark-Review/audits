# Narrative view: agent text/thinking + commands, no tool outputs. Usage: python3 -I narr.py viewer.json out.txt
import json, sys
v = json.load(open(sys.argv[1])); out = open(sys.argv[2], "w")
def t(s, n):
    s = s if isinstance(s, str) else json.dumps(s)
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + "…"
for i, e in enumerate(v["events"]):
    ty = e.get("type")
    if ty == "assistant":
        for b in e.get("blocks", []):
            if b.get("type") == "text": out.write(f"[{i}] SAY: {t(b['text'], 500)}\n")
            elif b.get("type") == "thinking" and b.get("thinking"): out.write(f"[{i}] THINK: {t(b['thinking'], 400)}\n")
            elif b.get("type") == "tool_use":
                inp = b.get("input", {})
                x = inp.get("command") or inp.get("file_path") or inp
                if b.get("name") in ("Write",): x = f"{inp.get('file_path')} :: {inp.get('content','')}"
                out.write(f"[{i}] {b.get('name')}: {t(x, 300)}\n")
    elif ty == "codex_item":
        it = e.get("item", {}); st = e.get("subtype")
        if st == "command_execution" and e.get("phase") == "completed": out.write(f"[{i}] CMD: {t(it.get('command'), 300)}\n")
        elif st == "agent_message": out.write(f"[{i}] SAY: {t(it.get('text',''), 500)}\n")
        elif st == "reasoning": out.write(f"[{i}] THINK: {t(it.get('text',''), 200)}\n")
        elif st in ("file_change", "web_search"): out.write(f"[{i}] {st}: {t(it, 300)}\n")
