import sys,glob
import pandas as pd,numpy as np
d=pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(sys.argv[1]+'/data/**/*.parquet',recursive=True)))
g0=0
for e,x in d.groupby('episode_index'):
    s=np.stack(x['observation.state']);a=np.stack(x['action']);f=s[:,7]+s[:,8]
    o={b[0]:np.stack(x[f'object_position.{b}_block']) for b in('green','blue','red')}
    print(e,'len',len(x),'| empty-closed',int((f<.004).sum()),'reopen@',int(np.argmax(f>.07)),'grasps',int(((a[1:,7]<0)&(a[:-1,7]>0)).sum()),'| start',{k:v[0].round(2).tolist() for k,v in o.items()},'| moved in 1st s (cm)',[round(float(100*np.linalg.norm(v[60]-v[0])),1) for v in o.values()],'| max joint step',np.abs(np.diff(a[:,:7],axis=0)).max().round(3),'| t0',round(g0/60,2)); g0+=len(x)
