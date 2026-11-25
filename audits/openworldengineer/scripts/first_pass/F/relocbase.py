import json, statistics as st
s = open('site/data.js').read(); i = s.index('window.RWE_DATA = ') + len('window.RWE_DATA = ')
D, _ = json.JSONDecoder().raw_decode(s[i:])
task='relocate-earthquake-sequence'
rows=[]
for m,res in D['results'].items():
    r=res[task]
    site=st.mean(r['scores'])
    alt=st.mean([max(0,(x-0.02805)/(1-0.02805)) for x in r['raw']])
    rows.append((site,m,alt))
rows.sort(reverse=True)
for site,m,alt in rows: print(f'{m:22} site={site:.4f} starter-anchored={alt:.4f} delta={alt-site:+.4f} lb_delta={(alt-site)/26*100:+.3f}pts')
# rank change?
print([m for _,m,_ in rows]); print([m for _,m,_ in sorted(rows,key=lambda x:-x[2])])
