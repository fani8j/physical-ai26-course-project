"""Side-by-side video: the same demo before (r4) and after (r5) cutting the pauses. python my_tools/show_trim.py EP OUT"""
import sys; sys.path.insert(0,"my_tools")
import numpy as np, av, pandas as pd, trim_plan as T
from PIL import Image, ImageDraw, ImageFont
ep,out=int(sys.argv[1]),sys.argv[2]; C=("observation.images.front","observation.images.wrist"); R="datasets/fanii1/toyblocks_"
F=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",17); f2=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",14)
d=T.read(R+"r4");x=d[d.episode_index==ep];S=np.stack(x["observation.state"]);K=T.keep_mask(S,np.stack(x["action"]));EV=2
def frames(n,step,lim):
    m=pd.read_parquet(f"{R}{n if ep else chr(114)+chr(52)}/meta/episodes/chunk-000/file-000.parquet").set_index("episode_index").loc[ep];v=[]
    if n=="r5" and ep==0: m=m.copy(); m["length"]=int(K.sum())  # demo 0 starts every file
    for c in C:
        a=int(round(m[f"videos/{c}/from_timestamp"]*60));o=[]
        with av.open(f"{R}{n}/videos/{c}/chunk-{m[f'videos/{c}/chunk_index']:03d}/file-{m[f'videos/{c}/file_index']:03d}.mp4") as i:
            for k,f in enumerate(i.decode(video=0)):
                if k>=a+m.length: break
                if k>=a and (k-a)%step==0: o.append(np.asarray(f.to_image().resize((400,300))))
        v.append(o)
    return v,int(m.length)
A,na=frames("r4",EV,0);B,nb=frames("r5",EV,0);assert na==len(K) and nb==K.sum()
W,H=820,740;c=av.open(out,"w");s=c.add_stream("libx264",rate=30);s.width,s.height,s.pix_fmt,s.options=W,H,"yuv420p",{"crf":"24"}
bar=lambda k,L:int(10+800*k/L)
for t in range(0,max(len(A[0]),len(B[0]))+45):
    im=Image.new("RGB",(W,H),(24,26,30));g=ImageDraw.Draw(im)
    for r,(v,n,nm) in enumerate(((A,na,"BEFORE"),(B,nb,"AFTER (pauses cut)"))):
        y=30+r*370;i=min(t,len(v[0])-1);k=min(i*EV,n-1);cut=r==0 and not K[k] and t<len(v[0])
        for j in(0,1): im.paste(Image.fromarray(v[j][i]),(10+j*400,y))
        g.text((10,y-24),f"{nm}   {k/60:4.1f} s / {n/60:.1f} s"+("   DONE" if t>=len(v[0]) else ""),font=F,fill=(255,255,255))
        if cut: g.rectangle((10,y,809,y+299),outline=(255,90,60),width=6);g.text((560,y-24),"ARM WAITING: CUT",font=F,fill=(255,110,80))
        yb=y+306;g.rectangle((10,yb,bar(n,na),yb+14),fill=(70,120,190))
        if r==0:
            for q in np.nonzero(~K)[0]: g.line((bar(q,na),yb,bar(q,na),yb+14),fill=(255,90,60))
        p=bar(k,na);g.line((p,yb-3,p,yb+17),fill=(255,255,255),width=3)
    g.text((10,717),"Orange on the bar = frames that were cut. Front camera left, wrist camera right.",font=f2,fill=(190,190,190))
    c.mux(s.encode(av.VideoFrame.from_image(im)))
c.mux(s.encode());c.close();print(out,na,nb,f"cut {na-nb} frames")
