import json,sys,re
web=sys.argv[1]
site_s=open(web+'/site-data.js').read(); site,_=json.JSONDecoder().raw_decode(site_s[site_s.index('{'):])
names=[t['name'] for t in site['tasks']]
want=sys.argv[2:]
for f,var in [('argon-live-data.js','ARGON_LIVE'),('live-leaderboard.js','GROK_LIVE'),('live-leaderboard.js','OPUS_LIVE')]:
  s=open(web+'/'+f).read(); m=re.search('const '+var+'=',s); d,_=json.JSONDecoder().raw_decode(s[m.end():])
  print(var, len(d['runs']))
  for i,r in enumerate(d['runs']):
    if i<len(names) and any(w.lower() in names[i].lower() for w in want):
      print('  ',names[i], r['key'], 'end',r['end'], ' '.join('%.1fh:%.3f'%(p['seconds']/3600,p['value']) for p in r['points']))
