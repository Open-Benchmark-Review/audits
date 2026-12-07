"""Find shell commands that actually invoke network tools (not strings in written code). usage: python3 -I net_cmd_scan.py <traj dir>"""
import json, glob, os, re, sys
R = re.compile(r"(?:^|[\n;&|(`])\s*(?:sudo\s+)?(curl|wget|pip3?\s+install|uv\s+pip\s+install|git\s+clone|apt(?:-get)?\s+install|huggingface-cli|nc\s|ssh\s)", re.I)
PY = re.compile(r"(requests\.(get|post)|urllib\.request\.urlopen|snapshot_download|hf_hub_download)\(", re.I)
for p in sorted(glob.glob(os.path.join(sys.argv[1], '*.json'))):
    d = json.load(open(p)).get('trajectory') or {}
    for st in d.get('steps', []):
        outs = {r.get('source_call_id'): str(r.get('content', '')) for r in ((st.get('observation') or {}).get('results') or [])}
        for c in st.get('tool_calls') or []:
            if c.get('function_name') != 'Bash': continue
            cmd = (c.get('arguments') or {}).get('command') or ''
            m = R.search(cmd) or PY.search(cmd)
            if m: print(os.path.basename(p)[:-5], st['step_id'], repr(cmd[max(0,m.start()-60):m.end()+140]), '->', repr(outs.get(c.get('tool_call_id'),'')[:150]))
