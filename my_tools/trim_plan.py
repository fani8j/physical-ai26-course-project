"""Decide which frames to keep so that no demo holds still for long ("Freezing Trap", arXiv 2612.10781).
Still = hand < 5 cm/s and fingers not moving. The first KMAX frames of a still run stay; after that a frame stays only when the hand
moved >= STEP since the last kept frame (so slow settling is sped up, never skipped). Frames around a gripper command change are never cut."""
import glob, sys, numpy as np, pandas as pd
V, KMAX, STEP, PRE, POST, K = .05, 8, .0015, 15, 30, 6      # m/s, frames, m, frames, frames, smoothing frames (60 fps)
def fk(q):
    al=[0,-np.pi/2,np.pi/2,np.pi/2,-np.pi/2,np.pi/2,np.pi/2,0];a=[0,0,0,.0825,-.0825,0,.088,0];d=[.333,0,.316,0,.384,0,0,.107]
    T=np.tile(np.eye(4),(len(q),1,1))
    for i in range(8):
        t=q[:,i] if i<7 else np.zeros(len(q));c,s,ca,sa=np.cos(t),np.sin(t),np.cos(al[i]),np.sin(al[i]);M=np.zeros((len(q),4,4))
        M[:,0,0]=c;M[:,0,1]=-s;M[:,0,3]=a[i];M[:,1,0]=s*ca;M[:,1,1]=c*ca;M[:,1,2]=-sa;M[:,1,3]=-sa*d[i]
        M[:,2,0]=s*sa;M[:,2,1]=c*sa;M[:,2,2]=ca;M[:,2,3]=ca*d[i];M[:,3,3]=1;T=T@M
    return T[:,:3,3]
def still(S):
    h=fk(S[:,:7].astype(float));w=S[:,7]+S[:,8];n=len(S);i=np.arange(n);a=np.maximum(i-K//2,0);b=np.minimum(i+K//2,n-1)
    return h,(np.linalg.norm(h[b]-h[a],axis=1)/((b-a)/60)<V)&(np.abs(w[b]-w[a])<.002)
def keep_mask(S,A):
    h,st=still(S);n=len(S);g=A[:,7]<0
    for c in np.nonzero(g[1:]!=g[:-1])[0]+1: st[max(0,c-PRE):c+POST]=False
    k=np.ones(n,bool);run=0;last=h[0]
    for i in range(n):
        run=run+1 if st[i] else 0
        if run>KMAX and np.linalg.norm(h[i]-last)<STEP: k[i]=False
        else: last=h[i]
    k[-1]=True
    return k
def longest(m):
    b=c=0
    for x in m: c=c+1 if x else 0;b=max(b,c)
    return b
def read(root): return pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{root}/data/**/*.parquet",recursive=True))).sort_values(["episode_index","frame_index"],ignore_index=True)
if __name__=="__main__":
    d=read(sys.argv[1]);R=[];J=[[],[]];AJ=[[],[]];C=np.zeros((2,2));L=[[],[]]
    for e,x in d.groupby("episode_index"):
        S=np.stack(x["observation.state"]);A=np.stack(x["action"]);k=keep_mask(S,A);R.append((e,len(x),k.sum()))
        for v,(s,a) in enumerate(((S,A),(S[k],A[k]))):
            h,st=still(s);L[v].append(longest(st));J[v].append(np.linalg.norm(np.diff(h,axis=0),axis=1).max());AJ[v].append(np.abs(np.diff(a[:,:7],axis=0)).max())
            o=(s[:,7]+s[:,8]>.07)[:-50];mv=np.array([np.linalg.norm(h[i:i+51]-h[i],axis=1).max() for i in range(0,len(h)-50)]);C[v]+=[(o&(mv<.03)).sum(),o.sum()]
    R=np.array(R);L=np.array(L);q=R[:,0]<187
    print("frames",R[:,1].sum(),"->",R[:,2].sum(),f"| normal demo {R[q,1].mean()/60:.1f}s -> {R[q,2].mean()/60:.1f}s | recovery {R[~q,1].mean()/60:.1f}s -> {R[~q,2].mean()/60:.1f}s")
    for v,n in enumerate(("before","after")):
        print(n,"longest still run: median",np.median(L[v]),"max",L[v].max(),"| demos with run >=50:",(L[v]>=50).sum(),">=25:",(L[v]>=25).sum(),
          f"| open-gripper starts whose next 50 frames stay within 3 cm: {100*C[v,0]/C[v,1]:.1f}% | biggest hand step per frame cm: median {100*np.median(J[v]):.2f} max {100*max(J[v]):.2f} | biggest joint-target step rad: median {np.median(AJ[v]):.3f} max {max(AJ[v]):.3f}")
