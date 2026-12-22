import json,statistics as st
rows=json.load(open('raw.json'))
assert ''.join(r['arm'] for r in rows)=='ADSASDDSAAS'
assert len({r['digest'] for r in rows[:3]})==1
metrics='timedRSS anon rate wall cpu timedCPU'.split()
for k in 'ADS':
 g=[r for r in rows if not r['audit'] and r['arm']==k]
 v=[st.median(r[m] for r in g)/(1024 if m in metrics[:2] else 1) for m in metrics]
 if k=='A':base=v
 print(k,len(g),'launches. Median MiB, samples/s or seconds')
 for m,x,y in zip(metrics,v,base):
  print(' ',m,round(x,3),round((x/y-1)*100,2),'%')
 print('rates',[r['rate'] for r in g])
print('S vs A paired throughput change (%)',[round(100*(rows[s]['rate']/rows[a]['rate']-1),2) for s,a in [(4,3),(7,8),(10,9)]])
import re
h={r['arm']:r['vmhwm'] for r in json.load(open('memory.json'))}
for k in 'ADS':
 print(k,'whole-process VmHWM MiB',round(h[k]/1024,3),'change %',round(100*(h[k]/h['A']-1),3))
def duration(r):
 a,b=map(float,re.findall(r'TIMED_(?:START|END)_UNIX=([0-9.]+)',r['log']))
 return b-a
for k in 'AS':
 v=[duration(r) for r in rows[3:] if r['arm']==k]
 print(k,v,st.median(v))
print('paired time changes %',[round(100*(duration(rows[s])/duration(rows[a])-1),2) for s,a in [(4,3),(7,8),(10,9)]])
