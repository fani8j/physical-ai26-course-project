"""Same observations, two policies: how far does each predicted 50-action chunk move the hand (FK)?"""
import sys,numpy as np,torch; sys.path.insert(0,"my_tools")
import io,contextlib
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
src=open("my_tools/stall_cause.py").read();ns={"np":np};exec(src[src.index("def fk"):src.index("B=(")],ns);fk=ns["fk"]
def pick(root,rid,eps,n,seed=0):
    ds=LeRobotDataset(rid,root=root);hf=ds.hf_dataset.with_format("numpy");S=np.stack(hf["observation.state"]);ep=np.array(hf["episode_index"]);h=fk(S[:,:7].astype(float));w=S[:,7]+S[:,8]
    N=50;mv=np.full(len(S),np.nan);mv[:-N]=np.linalg.norm(h[N:]-h[:-N],axis=1);ok=np.r_[ep[N:]==ep[:-N],np.zeros(N,bool)]&(w>.07)&eps(ep)
    return ds,ok,mv,h,np.random.default_rng(seed)
sets={}
ds,ok,mv,h,r=pick("datasets/fanii1/toyblocks_r1_local","fanii1/toyblocks_r1_local",lambda e:e>=0,0)
zg=h[:,2].min();hov=(h[:,2]>zg+.1)&(h[:,2]<zg+.3)
sets["unseen normal demos, arm moving to a block"]=(ds,r.choice(np.nonzero(ok&hov&(mv>.08))[0],64,replace=False),mv)
sets["unseen normal demos, arm still above a block"]=(ds,r.choice(np.nonzero(ok&hov&(mv<.03))[0],64,replace=False),mv)
ds,ok,mv,h,r=pick("datasets/fanii1/toyblocks_rec_local","fanii1/toyblocks_rec_local",lambda e:e>=0,0)
fr=np.array(ds.hf_dataset.with_format("numpy")["frame_index"])
sets["recovery demos, first 1-4 s (slow part)"]=(ds,r.choice(np.nonzero(ok&(fr>60)&(fr<240))[0],64,replace=False),mv)
for name,p in (("old","checkpoints/smolvla_toyblocks_r2"),("new","checkpoints/smolvla_toyblocks_r3")):
    pol=SmolVLAPolicy.from_pretrained(p).to("cuda").eval();pre,post=make_pre_post_processors(pol.config,pretrained_path=p)
    for k,(ds,idx,mv) in sets.items():
        out=[];st=0;torch.manual_seed(0)
        for i in range(0,len(idx),8):
            b=[ds[int(j)] for j in idx[i:i+8]]
            o={c:torch.stack([x[c] for x in b]) for c in("observation.state","observation.images.front","observation.images.wrist")};o["task"]=[x["task"] for x in b]
            with torch.inference_mode(): a=pol.predict_action_chunk(pre(o))
            a=torch.stack([post(a[:,t]) for t in range(a.shape[1])],1).float().cpu().numpy()
            s=o["observation.state"].numpy()[:,:7].astype(float);out+=list(np.linalg.norm(fk(a[:,-1,:7].astype(float))-fk(s),axis=1))
        out=np.array(out);print(f"{name} | {k:48s} demo median {100*np.median(mv[idx]):5.1f} cm | model median {100*np.median(out):5.1f} cm | model <3 cm: {100*(out<.03).mean():3.0f}%",flush=True)
    del pol;torch.cuda.empty_cache()
