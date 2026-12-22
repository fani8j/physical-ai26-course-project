"""Split the miss-correction plan (19 rounds) between the PCs: hucenrotia-ai does rounds 0..K-1, this PC a selection of the rest
(at most 4 snapshots per source episode over both). Prints the snapshot ids for CORR_SIDS and the number of rounds."""
import sys, os, collections
K=int(sys.argv[1]); src=open("my_tools/generate_corrections.py").read().split("_HOOK = ")[0].replace("_SRC = _RP(__file__)","_SRC = _RP('my_tools/x.py')")
sys.argv=["x","--num_envs","6"]; os.environ.pop("CORR_SNAPSHOTS",None); exec(src)
S=load_snapshots(",".join(f"logs_r5/capture_r5_{s}" for s in(9300,9301,9302)))
P=build_plan(S,6,min_gap=0.07,crowded="skip",only="miss"); ep=lambda s:(s["sid"].split(":")[0],s["episode"])
c=collections.Counter(ep(s) for r in P[:K] for s in r["snaps"]); pick=[]
for s in (s for r in P[K:] for s in r["snaps"]):
    if c[ep(s)]<4: c[ep(s)]+=1; pick.append(s)
p2=build_plan(pick,6,min_gap=0.07,crowded="skip",only="miss")
print("first rounds",[[s["sid"][11:] for s in r["snaps"]] for r in P[:2]],file=sys.stderr)
print("plan rounds",len(P),"| remote",sum(len(r["snaps"]) for r in P[:K]),"| here",len(pick),"in",len(p2),"rounds",[len(r["snaps"]) for r in p2],"| usable total",sum(min(v,4) for v in c.values()),"of",len(c),"episodes",file=sys.stderr)
print(",".join(s["sid"] for s in pick)); print(len(p2))
