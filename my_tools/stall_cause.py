"""Where do demos show a nearly still arm with an open gripper, compared with where the r3 policy froze?"""
import sys,glob,numpy as np,pandas as pd; sys.path.insert(0,"my_tools")
from analyse_rec import load
def fk(q):
    al=[0,-np.pi/2,np.pi/2,np.pi/2,-np.pi/2,np.pi/2,np.pi/2,0];a=[0,0,0,.0825,-.0825,0,.088,0];d=[.333,0,.316,0,.384,0,0,.107]
    T=np.tile(np.eye(4),(len(q),1,1))
    for i in range(8):
        t=q[:,i] if i<7 else np.zeros(len(q));c,s,ca,sa=np.cos(t),np.sin(t),np.cos(al[i]),np.sin(al[i]);M=np.zeros((len(q),4,4))
        M[:,0,0]=c;M[:,0,1]=-s;M[:,0,3]=a[i];M[:,1,0]=s*ca;M[:,1,1]=c*ca;M[:,1,2]=-sa;M[:,1,3]=-sa*d[i]
        M[:,2,0]=s*sa;M[:,2,1]=c*sa;M[:,2,2]=ca;M[:,2,3]=ca*d[i];M[:,3,3]=1;T=T@M
    return T[:,:3,3]
B=("green","blue","red")
d=pd.concat(pd.read_parquet(f) for f in sorted(glob.glob("datasets/fanii1/toyblocks_r3/data/**/*.parquet",recursive=True))).sort_values(["episode_index","frame_index"])
S=np.stack(d["observation.state"]);ep=d.episode_index.to_numpy();fr=d.frame_index.to_numpy();P=np.stack([np.stack(d[f"object_position.{b}_block"]) for b in B],1)
h=fk(S[:,:7].astype(float));w=S[:,7]+S[:,8];same=np.r_[False,ep[1:]==ep[:-1]]
# fit robot base from the red grasp: hand xy = block xy at lift
g=np.nonzero(same&(w<.06)&(np.r_[1,w[:-1]]>=.06)&(h[:,2]<np.percentile(h[:,2],15)))[0]+20;g=g[g<len(h)]
t=np.array([P[i,np.argmax(P[min(i+40,len(P)-1),:,2]-P[i-25,:,2]),:] for i in g]);X=h[g]
m=t.mean(0)-0;A,Bm=X[:,:2]-X[:,:2].mean(0),t[:,:2]-t[:,:2].mean(0);U,_,V=np.linalg.svd(A.T@Bm);R=(U@np.diag([1,np.linalg.det(U@V)])@V)
H=np.c_[(h[:,:2]-X[:,:2].mean(0))@R+t[:,:2].mean(0),h[:,2]]
print("base fit residual cm (median)",np.round(100*np.median(np.linalg.norm(H[g,:2]-t[:,:2],axis=1)),2),"grasps",len(g),"hand z at grasp",np.median(h[g,2]).round(3))
N=50;end=np.r_[ep[N:]==ep[:-N],np.zeros(N,bool)];mv=np.full(len(h),np.nan);mv[:-N]=np.linalg.norm(h[N:]-h[:-N],axis=1);mv[~end]=np.nan
op=(w>.07)&end;tab=H[:,0]>3.2
for n,mk in(("r2",ep<187),("recovery",ep>=187)):
    for z,zm in(("over the box",~tab),("over the table",tab)):
        q=op&mk&zm;st=q&(mv<.03);print(f"{n:9s} open gripper {z:15s} frames {q.sum():6d}  hand moves <3 cm in next 50 frames: {st.sum():5d} = {100*st.sum()/max(q.sum(),1):4.1f}%","episodes",len(set(ep[st])),"z-above-grasp med",np.round(np.median(h[st,2])-np.median(h[g,2]),2) if st.any() else "","sec",np.percentile(fr[st]/60,[10,50,90]).round(1) if st.any() else "")
z0=np.median(h[g,2])
# freeze points of the policy
D="logs_eval/r3_s43_h50";F=[]
for e in load(D):
    a=np.load(f"{D}/ep{e['episode']:02d}.npy");t=a[:,0];k=a[:,19:22];f=a[:,22]+a[:,23]
    i=0
    while i<len(t):
        j=i
        while j<len(t) and np.linalg.norm(k[j]-k[i])<.03:j+=1
        if t[j-1]-t[i]>5 and f[i]>.07: F.append((e["episode"],e["ok"],round(float(t[i]),1),round(float(t[j-1]-t[i]),1),k[i:j].mean(0),[b for b in range(3) if not e["inbox"][b]],a[i,10:19].reshape(3,3)));i=j
        else:i+=3
gz=np.median([a[21] for e in load(D)[:20] for a in [np.load(f"{D}/ep{e['episode']:02d}.npy")[np.abs(np.load(f"{D}/ep{e['episode']:02d}.npy")[:,0]-e["att"][0][0]-.3).argmin()]]])
print("policy freezes >5 s:",len(F),"rollout hand z at grasp",round(float(gz),3))
for x in F:
    p=x[4].copy();p[2]-=gz;q=np.c_[H[:,:2],h[:,2]-z0];dd=np.linalg.norm(q-p,axis=1);nx=x[5][0] if x[5] else 2
    out=[]
    for mk in(ep<187,ep>=187):
        c=mk&op&(dd<.04);out.append((int(c.sum()),len(set(ep[c])),round(float(np.nanmedian(mv[c])),2) if c.any() else None,round(100*float((mv[c]<.03).mean())) if c.any() else None))
    print("ep",x[0],"ok" if x[1] else "FAIL",f"t={x[2]} for {x[3]}s height+{p[2]:.2f} xy-off-next-block(cm) {np.round(100*(x[4][:2]-x[6][nx][:2]),0)} next={B[nx]}","| demo frames within 4 cm (n, episodes, median next motion m, %still): r2",out[0],"rec",out[1])
