from pathlib import Path
import os,subprocess as sp,time,re,hashlib,json
with open('test.csv','rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()=='acad5003334d1ac6f8ee3cc0ca0df0c4b9d1b741b3e6ca2961cc0795063bf170'
rows=[]
for k in 'ASD':
 env=dict({k:v for k,v in os.environ.items() if not k.startswith('OPENNN_')},OMP_NUM_THREADS='1',OPENNN_THREADS='1',OMP_DYNAMIC='FALSE',OMP_WAIT_POLICY='PASSIVE')
 for key in ['DUMP_FP32','STREAM_ROWS']:env.pop(key,None)
 if k=='S':env['STREAM_ROWS']='1'
 cmd=['taskset','-c',str(min(os.sched_getaffinity(0))),'./'+dict(A='stock',D='candidate',S='candidate')[k],'infer','test.csv','1','4096','1024','2','relu','cpu','fp32']
 parent=int(re.search(r'VmHWM:\s+(\d+)',Path('/proc/self/status').read_text())[1])
 assert parent<32000
 p=sp.Popen(cmd,env=env,stdout=sp.PIPE,text=True)
 peak=hwm=0
 while True:
  pid,status,ru=os.wait4(p.pid,os.WNOHANG)
  if pid:
   p.returncode=os.waitstatus_to_exitcode(status);break
  try:
   d={n:int(v) for n,v in re.findall(r'(VmRSS|VmHWM):\s+(\d+)',Path(f'/proc/{p.pid}/status').read_text())}
   peak=max(peak,d.get('VmRSS',0));hwm=max(hwm,d.get('VmHWM',0))
  except OSError:pass
  time.sleep(.005)
 log=p.stdout.read()
 assert p.returncode==0 and 'RESULT=OK' in log
 rows.append(dict(arm=k,parent=parent,peak=ru.ru_maxrss,vmhwm=hwm,rss=peak,cmd=cmd,log=log))
 print(k,parent,ru.ru_maxrss,hwm,peak,flush=True)
 Path('memory.json').write_text(json.dumps(rows,indent=2))
