"""One line per recorded test: success, open-gripper hover >= 6 s, misses, recoveries, real drops outside the box."""
import sys; sys.path.insert(0,"my_tools")
import numpy as np
from analyse_rec import load,LO,HI
tot={}
for d in sys.argv[1:]:
    r=[]
    for e in load(d):
        a=np.load(f"{d}/ep{e['episode']:02d}.npy");t=a[:,0];k=a[:,19:22];o=a[:,22]+a[:,23]>.07;hov=False
        for i in range(0,len(t),2):
            j=np.searchsorted(t,t[i]+6)
            if j<len(t) and o[i:j+1].all() and (np.linalg.norm(k[i:j+1]-k[i],axis=1)<.03).all(): hov=True;break
        box=a[:,1:10].reshape(-1,3,3);w=a[:,10:19].reshape(-1,3,3);dr=False
        for b in range(3):
            up=w[:,b,2]>w[15,b,2]+.05;inb=((box[:,b]>LO)&(box[:,b]<HI)).all(1)
            dr|=any(up[i-1] and not up[i] and not inb[max(0,i-2):i+30].any() for i in range(16,len(t)-5))
        r.append((e["ok"],hov,any(not x[2] for x in e["att"]),dr,any(e["fell"]),e["seconds"]))
    r=np.array(r,float);ok=r[:,0]>0;m=r[:,2]>0
    print(f"{d.split('/')[-1]:16s} success {int(ok.sum())}/{len(r)} | hover>=6s {int(r[:,1].sum())} (in failures {int(r[~ok,1].sum())}/{int((~ok).sum())}) | with a miss {int(m.sum())}, of these succeeded {int((m&ok).sum())} | drops {int(r[:,3].sum())} | block off table {int(r[:,4].sum())} | success time {r[ok,5].mean():.1f}s")
