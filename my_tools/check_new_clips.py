"""Checks of trimmed new clips: longest still run, largest action step, how far the target block moved before the gripper closed."""
import sys,json,numpy as np; sys.path.insert(0,'my_tools'); import trim_plan as T
for n in sys.argv[1:]:
    LIM=5 if 'aim' in n else 1e9   # corrections: the block may be touched by the failed try
    d=T.read(f'datasets/fanii1/{n}'); L=[];J=[];M=[];F=[]
    for e,x in d.groupby('episode_index'):
        S=np.stack(x['observation.state']);A=np.stack(x['action']);h,s=T.still(S);L.append(T.longest(s));J.append(np.abs(np.diff(A[:,:7],axis=0)).max());F.append(len(x))
        c=np.nonzero(A[:,7]<0)[0]; c=c[0] if len(c) else len(A)-1
        P={b:np.stack(x[f'object_position.{b}_block']) for b in('green','blue','red')}; b=max(P,key=lambda b:P[b][-1,2]-P[b][0,2])
        M.append(np.linalg.norm(P[b][c,:2]-P[b][0,:2])*1000)
    bad=[i for i in range(len(L)) if L[i]>(26 if 'aim' in n else 30) or J[i]>.39 or M[i]>LIM]; json.dump(bad,open(f'datasets/fanii1/{n}/meta/exclude.json','w')); print(n,'excluded',len(bad),bad)
    L,J,M,F=map(np.array,(L,J,M,F)); print(n,'episodes',len(L),'frames',F.sum(),'| longest still',L.max(),'>26:',(L>26).sum(),'| action step median %.3f max %.3f, >0.39 rad: %d'%(np.median(J),J.max(),(J>.39).sum()),'| target moved before closing mm median %.1f 95%% %.1f max %.1f, >5: %d'%(np.median(M),np.percentile(M,95),M.max(),(M>5).sum()),'| NaN',bool(np.isnan(np.stack(d['action'])).any()))
