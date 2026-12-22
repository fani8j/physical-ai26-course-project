"""Failure analysis of a REC_DIR folder written by rollout_record.py: python my_tools/analyse_rec.py DIR..."""
import json, sys
import numpy as np
LO, HI = np.array([-.1425, -.0959, 0]), np.array([.1332, .0932, .11])
N = ("green", "blue", "red")
def load(d):
    out = []
    for l in open(f"{d}/episodes.jsonl"):
        e = json.loads(l); a = np.load(f"{d}/ep{e['episode']:02d}.npy"); t = a[:, 0]
        box, w = a[:, 1:10].reshape(-1, 3, 3), a[:, 10:19].reshape(-1, 3, 3)
        hand, f = a[:, 19:22], a[:, 22] + a[:, 23]
        inb = ((box > LO) & (box < HI)).all(2)
        z0 = w[2, :, 2]; up = w[:, :, 2] > z0 + .05
        ok = e["status"] == "succeeded"
        # a grasp attempt = fingers leave the open position while the hand is low, away from the box
        att = []; armed = True
        for i in range(1, len(t)):
            if f[i] > .07: armed = True
            if armed and f[i] < .06 and np.linalg.norm(hand[i, :2] - [3.0, .8]) > .2:
                armed = False
                j = min(i + 45, len(t) - 1)                       # 3 s later
                free = [b for b in range(3) if not inb[i, b] and w[i, b, 2] > .3]
                if not free: att.append((t[i], -1, False, np.nan, np.nan)); continue
                dist = [np.linalg.norm(hand[i, :2] - w[i, b, :2]) for b in free]
                b = free[int(np.argmin(dist))]
                got = bool(up[i:j + 1, b].any())
                att.append((t[i], b, got, *(hand[i, :2] - w[i, b, :2])))
        e.update(ok=ok, att=att, inbox=[bool(x) for x in inb[-1]], fell=[bool(w[:, b, 2].min() < .2) for b in range(3)],
                 lifted=[bool(up[:, b].any()) for b in range(3)], n_in=3 if ok else int(inb[-1].sum()))
        out.append(e)
    return out
if __name__ == "__main__":
    for d in sys.argv[1:]:
        E = load(d); F = [e for e in E if not e["ok"]]; S = [e for e in E if e["ok"]]
        print(f"\n== {d}: {len(S)}/{len(E)}  success time {np.mean([e['seconds'] for e in S]):.1f}s (max {max(e['seconds'] for e in S):.0f})")
        print("statuses", "".join(e["status"][0] for e in E))
        miss = lambda e: sum(not a[2] for a in e["att"])
        for n, G in (("success", S), ("failure", F)):
            print(n, "episodes with >=1 missed grasp", sum(miss(e) > 0 for e in G), "/", len(G), "| mean misses %.2f" % np.mean([miss(e) for e in G]), "| hist", np.bincount([miss(e) for e in G]).tolist())
        print("failures: blocks in box at end", np.bincount([e["n_in"] for e in F], minlength=4).tolist(), "| with a block off the table", sum(any(e["fell"]) for e in F))
        print("failures missing block", {N[b]: sum(not e["inbox"][b] for e in F) for b in range(3)}, "fell", {N[b]: sum(e["fell"][b] for e in F) for b in range(3)})
        A = [a for e in E for a in e["att"]]; first = [e["att"][0] for e in E if e["att"]]
        for b in range(3):
            q = [a for a in A if a[1] == b]; g = np.array([a[3:] for a in q if a[2]]); m = np.array([a[3:] for a in q if not a[2]])
            s = f"{N[b]:5s} grasps {sum(a[2] for a in q)}/{len(q)} ok"
            if len(g): c = np.median(g, 0); s += f" | hand-block offset of good grasps {np.round(c*100,1)} cm, spread {np.round(g.std(0)*100,1)}"
            if len(g) and len(m): s += f" | misses off by median {np.median(np.linalg.norm(m-c,axis=1))*100:.1f} cm, bias {np.round((np.median(m,0)-c)*100,1)}"
            print(s)
        print("no free block near:", sum(a[1] < 0 for a in A))
        print("first grasp ok:", sum(a[2] for a in first), "/", len(first), "| success when first grasp ok", [sum(e["ok"] for e in E if e["att"] and e["att"][0][2] is v) for v in (True, False)])
        # what follows a miss
        nxt = [(e["att"][i + 1][0] - e["att"][i][0]) for e in E for i in range(len(e["att"]) - 1) if not e["att"][i][2]]
        print("seconds from a miss to the next attempt: median %.1f" % np.median(nxt))
