import math
import os,time,json,subprocess as sp,hashlib,re,struct,resource
from pathlib import Path
with open('test.csv','rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()=='acad5003334d1ac6f8ee3cc0ca0df0c4b9d1b741b3e6ca2961cc0795063bf170'
rows=[]
cpu=str(sorted(os.sched_getaffinity(0))[0])
for i,k in enumerate('ADS'+'ASD'+'DSA'+'AS'):
 audit=i<3
 env=dict({k:v for k,v in os.environ.items() if not k.startswith('OPENNN_')},OMP_NUM_THREADS='1',OPENNN_THREADS='1',OMP_DYNAMIC='FALSE',OMP_WAIT_POLICY='PASSIVE')
 for key in ['DUMP_FP32','STREAM_ROWS']:env.pop(key,None)
 if k=='S':env['STREAM_ROWS']='1'
 if audit:env['DUMP_FP32']=k+'.bin'
 exe=dict(A='reference' if audit else 'stock',D='candidate',S='candidate')[k]
 cmd=['taskset','-c',cpu,'./'+exe,'infer','test.csv','1' if audit else '3','4096','1024','2','relu','cpu','fp32']
 start=time.monotonic()
 p=sp.Popen(cmd,stdout=sp.PIPE,text=True,env=env)
 samples=[]
 while True:
  pid,status,ru=os.wait4(p.pid,os.WNOHANG)
  if pid:
   p.returncode=os.waitstatus_to_exitcode(status)
   break
  try:
   st=Path(f'/proc/{p.pid}/status').read_text()
   stat=Path(f'/proc/{p.pid}/stat').read_text().split()
   d={n:int(v) for n,v in re.findall(r'(VmRSS|RssAnon|RssFile|Threads):\s+(\d+)',st)}
   if 'RssAnon' in d:samples.append((time.time(),d,(int(stat[13])+int(stat[14]))/os.sysconf('SC_CLK_TCK')))
  except (OSError,IndexError):pass
  time.sleep(.01)
 wall=time.monotonic()-start
 log=p.stdout.read()
 assert p.returncode==0 and 'RESULT=OK' in log and 'parameters=1080321' in log,log
 a,b=map(float,re.findall('TIMED_(?:START|END)_UNIX=([0-9.]+)',log))
 timed=[r for r in samples if a<=r[0]<=b]
 assert timed and all(x[1]['Threads']==1 for x in timed), 'Expected one thread during timed window'
 def peak(key,sub=samples):return max(x[1][key] for x in sub)
 r=dict(arm=k,audit=audit,wall=wall,cpu=ru.ru_utime+ru.ru_stime,anon=peak('RssAnon'),timedRSS=peak('VmRSS',timed),timedCPU=timed[-1][2]-timed[0][2],threads=peak('Threads'),rate=int(re.search('samples_per_sec=(\\d+)',log)[1]),cmd=cmd,log=log)
 if audit:
  data=Path(k+'.bin').read_bytes()
  assert len(data)==499712*3*4 and all(math.isfinite(x[0]) for x in struct.iter_unpack('f',data))
  r['digest']=hashlib.sha256(data).hexdigest()
  print(k,r['digest'],flush=True)
  assert data==Path('A.bin').read_bytes()
 rows.append(r)
 Path('raw.json').write_text(json.dumps(rows,indent=2))
 print(k,audit,r['timedRSS'],r['rate'],round(wall,2),round(r['cpu'],2),flush=True)
