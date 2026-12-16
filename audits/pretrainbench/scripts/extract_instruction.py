# Extract the rendered task instruction (from "# Overview" to "fraction of a second.") quoted in a trace's ps output,
# normalize whitespace and shell quoting, and write to out file.
# usage: python3 -I extract_instruction.py <trace.json.dl> <step> <out.txt>
import json, sys, re
d = json.load(open(sys.argv[1])); o = d['steps'][int(sys.argv[2])]['o']
o = o.replace("'\"'\"'", "'")
a = o.find('# Overview')
b = o.find('fraction of a second.', a)
seg = o[a:b + len('fraction of a second.')]
seg = re.sub(r'\s+', ' ', seg)
open(sys.argv[3], 'w').write(seg.replace('. ', '.\n').replace(' * ', '\n* ').replace(' # ', '\n# '))
print(len(seg))
