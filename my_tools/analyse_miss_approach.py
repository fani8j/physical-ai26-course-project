"""analyse_miss_approach.py <capture dir>... [--csv out.csv] : how the hand approached before every grasp attempt (miss or good) of a capture run.
Reads the per-episode traces epNNN.npy of capture_failures.py (15 fps; columns: t | hand env frame (3) | hand box frame (3) | 3 blocks env frame (9) |
3 blocks box frame (9) | fingers (2)); the hooks are not involved.
A grasp attempt = the finger sum drops below 0.07 m after having been open while the hand is away from the box (|x| > 0.20 or |y| > 0.16 in the box
frame). It is a GOOD grasp when a block rises > 5 cm within the next 2 s, else a MISS. The block is the free (not in the box) block nearest to the hand in xy.
For hand heights of 15, 10 and 5 cm above the grasp height before the closing (the last downward crossing, linearly interpolated) it reports the hand
position minus the block centre and minus the state machine's grasp anchor (block pulled towards the robot base by the per-object retreat plus the per-object xy offset),
in mm, world x and y (the robot looks along +y). Grasp height = 0.476 m = table top 0.364 m + 0.112 m (hand origin to fingertip), the lowest hand height
the arm reaches; the median hand height at the closing is printed as well."""
import csv
import glob
import json
import sys

import numpy as np

Z_REF = 0.476
HEIGHTS = (0.15, 0.10, 0.05)
NAMES = ("green", "blue", "red")
YAW_OFF = {"green": 0.378, "blue": np.pi / 2, "red": 0.0}  # the state machine's grasp yaw = block yaw + this (+- 0.15 rad jitter)
RETREAT = {"green": 0.0, "blue": 0.025, "red": 0.0}
XY_OFF = {"green": (-0.005, -0.01), "blue": (-0.04, 0.015), "red": (0.0, 0.0)}
BASE_XY = np.array([3.3, 0.35])
LO, HI = np.array([-.1425, -.0959, 0]), np.array([.1332, .0932, .11])


def fold(x):
    """the gripper is symmetric under a turn of pi: fold an angle to (-pi/2, pi/2]"""
    return (x + np.pi / 2) % np.pi - np.pi / 2


def anchor(name, blk_xy):
    d = blk_xy - BASE_XY
    a = blk_xy - RETREAT[name] * d / max(np.linalg.norm(d), 1e-6)
    return a + np.array(XY_OFF[name])


def attempts(path):
    a = np.load(path)
    t, hand, hbox = a[:, 0], a[:, 1:4], a[:, 4:7]
    blk, bbox, f = a[:, 7:16].reshape(-1, 3, 3), a[:, 16:25].reshape(-1, 3, 3), a[:, 25] + a[:, 26]
    inb = ((bbox > LO) & (bbox < HI)).all(2)
    out, armed = [], True
    for i in range(1, len(t)):
        if f[i] > 0.07:
            armed = True
        if armed and f[i] < 0.07 and (abs(hbox[i, 0]) > 0.20 or abs(hbox[i, 1]) > 0.16):
            armed = False
            free = [b for b in range(3) if not inb[i, b] and blk[i, b, 2] > 0.3]
            if not free:
                continue
            b = free[int(np.argmin([np.linalg.norm(hand[i, :2] - blk[i, k, :2]) for k in free]))]
            j = min(len(t) - 1, i + 30)
            good = bool((blk[i:j + 1, b, 2] - blk[i, b, 2]).max() > 0.05)
            row = {"t_close": round(float(t[i]), 2), "block": NAMES[b], "good": good, "hand_z_close_mm": round(1000 * float(hand[i, 2]), 1),
                   "n_free": len(free)}
            if a.shape[1] >= 31:  # yaw columns (runs from 2026-12-14 evening on): hand yaw minus the state machine's grasp yaw of that block, folded, in degrees
                row["yaw_err_close"] = np.degrees(fold(a[i, 27] - (a[i, 28 + b] + YAW_OFF[NAMES[b]])))
                row["block_yaw_rel_hand_close"] = np.degrees(fold(a[i, 28 + b] - a[i, 27]))
            for h in HEIGHTS:
                above = np.nonzero(hand[:i + 1, 2] - Z_REF >= h)[0]
                key = int(round(100 * h))
                if len(above) == 0 or above[-1] == i:
                    row.update({f"dx{key}": np.nan, f"dy{key}": np.nan, f"ax{key}": np.nan, f"ay{key}": np.nan})
                    continue
                k = above[-1]  # last frame at or above the height; the crossing lies between k and k+1
                w = ((hand[k, 2] - Z_REF) - h) / max(hand[k, 2] - hand[k + 1, 2], 1e-9)
                p = hand[k, :2] + w * (hand[k + 1, :2] - hand[k, :2])
                bp = blk[k, b, :2] + w * (blk[k + 1, b, :2] - blk[k, b, :2])
                row.update({f"dx{key}": 1000 * (p[0] - bp[0]), f"dy{key}": 1000 * (p[1] - bp[1])})
                an = anchor(NAMES[b], bp)
                row.update({f"ax{key}": 1000 * (p[0] - an[0]), f"ay{key}": 1000 * (p[1] - an[1])})
            out.append(row)
    return out


def pct(x):
    x = np.asarray([v for v in x if not np.isnan(v)])
    return "n=0" if len(x) == 0 else f"n={len(x)} 5/50/95%: " + "/".join(f"{np.percentile(x, q):.0f}" for q in (5, 50, 95))


if __name__ == "__main__":
    args = sys.argv[1:]
    csv_out = args[args.index("--csv") + 1] if "--csv" in args else None
    dirs = [a for a in args if a != "--csv" and a != csv_out]
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/ep*.npy")):
            ep = int(f.split("ep")[-1][:3])
            for r in attempts(f):
                rows.append({"dir": d.rstrip("/").split("/")[-1], "episode": ep, **r})
    if csv_out:
        with open(csv_out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(rows)} grasp attempts in {len(dirs)} folder(s): {sum(r['good'] for r in rows)} good, {sum(not r['good'] for r in rows)} misses")
    for blk in NAMES:
        for kind, sel in (("MISS", False), ("good", True)):
            x = [r for r in rows if r["block"] == blk and r["good"] == sel]
            if not x:
                continue
            print(f"\n{blk} {kind}: {len(x)} attempts, hand z at closing median {np.median([r['hand_z_close_mm'] for r in x]):.0f} mm")
            for h in HEIGHTS:
                k = int(round(100 * h))
                dist = [np.hypot(r[f"dx{k}"], r[f"dy{k}"]) for r in x]
                print(f"  {k:2d} cm above grasp height: hand-block distance mm {pct(dist)} | y {pct([r[f'dy{k}'] for r in x])} | x {pct([r[f'dx{k}'] for r in x])}"
                      f" | hand-anchor y {pct([r[f'ay{k}'] for r in x])}")
            if "yaw_err_close" in x[0]:
                ye = np.array([r["yaw_err_close"] for r in x])
                print(f"  yaw error at the closing (hand yaw - grasp yaw, folded to +-90 deg): deg {pct(ye)}, |error| > 15 deg: {np.mean(np.abs(ye) > 15):.2f}; "
                      f"block yaw relative to the hand: {pct([r['block_yaw_rel_hand_close'] for r in x])}")
            k = 10
            ys = np.array([r["dy10"] for r in x if not np.isnan(r["dy10"])])
            if len(ys):
                print(f"  at 10 cm: share y < -10 mm {np.mean(ys < -10):.2f}, y > +10 mm {np.mean(ys > 10):.2f}")
