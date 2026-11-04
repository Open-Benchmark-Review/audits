"""List or print workspace files. python3 -I ws.py workspace.json [path-substring]"""
import json,sys
w=json.load(open(sys.argv[1]))
if len(sys.argv)<3:
    for f in w['files']:
        print(f['size'], 'I' if f.get('inlined') else '-', f['path'])
else:
    for f in w['files']:
        if f['path']==sys.argv[2] or (sys.argv[2].startswith('~') and sys.argv[2][1:] in f['path']):
            print('=====', f['path']); print(f.get('text','<not inlined>'))
