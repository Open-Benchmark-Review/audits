"""Print the last non-empty agent message. usage: python3 -I final_msg.py <trial json> [maxchars]"""
import json, sys
d = json.load(open(sys.argv[1])); n = int(sys.argv[2]) if len(sys.argv) > 2 else 2500
st = d['trajectory']['steps']
fin = [x for x in st if x.get('source') == 'agent' and (x.get('message') or '').strip()][-1]
print('FINAL', fin['step_id'], '/', st[-1]['step_id'], fin['message'][:n])
