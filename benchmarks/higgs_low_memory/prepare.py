import math,gzip,csv,hashlib
with gzip.open('HIGGS.csv.gz','rt') as f:
 sums=[0.]*28
 sq=[0.]*28
 for j in range(10500000):
  row=next(f).rstrip('\n').split(',')
  assert len(row)==29
  for i,value in enumerate(map(float,row[1:])):
   sums[i]+=value
   sq[i]+=value*value
  if j%1000000==0: print(j,flush=True)
 means=[v/10500000 for v in sums]
 std=[math.sqrt(max(v/10500000-m*m,1e-12)) for v,m in zip(sq,means)]
 with open('test.csv','w',newline='') as out:
  w=csv.writer(out)
  for n,line in enumerate(f,1):
   row=line.rstrip('\n').split(',')
   assert len(row)==29
   w.writerow([f'{(float(row[i+1])-means[i])/std[i]:.6g}' for i in range(28)]+[row[0]])
 assert n==500000
with open('test.csv','rb') as f: print(n,hashlib.file_digest(f,'sha256').hexdigest())
