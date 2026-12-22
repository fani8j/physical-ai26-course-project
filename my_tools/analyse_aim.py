"""analyse_aim.py <dataset root> <repo_id> [wall seconds of the run]: checks of an aim-clip dataset (see generate_aim.py).
Uses meta/aim_source.jsonl (online sim values) and the recorded episodes (trim_plan.still/longest, FK height before the grasp)."""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, "my_tools")
import trim_plan as T

root, repo = sys.argv[1], sys.argv[2]
wall = float(sys.argv[3]) if len(sys.argv) > 3 else None
R = [json.loads(line) for line in open(f"{root}/meta/aim_source.jsonl")]
print(f"attempts {len(R)}, saved {sum(r['success'] for r in R)}")
for sc, nm in (("G", "green next"), ("R", "red next (G+B in box)"), ("B", "blue next (G in box)")):
    x = [r for r in R if r["scenario"] == sc]
    if x:
        print(f"  scenario {sc} {nm}: saved {sum(r['success'] for r in x)}/{len(x)}; not held {sum(not r['held'] for r in x if r['valid'] and not r['fell'])}; fell {sum(r['fell'] for r in x)}; invalid start {sum(not r['valid'] for r in x)}")
ok = [r for r in R if r["success"]]
if ok:
    f = lambda k: np.array([r[k] for r in ok], dtype=float)
    print("saved clips: offset cm", np.round([f("offset_cm").min(), f("offset_cm").max()], 2), "height cm", np.round([f("height_cm").min(), f("height_cm").max()], 1),
          "h_raised", int(sum(r["h_raised"] for r in ok)), "start IK error mm max", f("ik_err_mm").max())
    et = np.array([r["err_at_top_mm"] for r in ok if r["err_at_top_mm"] is not None])
    print(f"horizontal error when the fingertips are 1 cm above the block top (sim, online): n={len(et)} median {np.median(et):.2f} mm, max {et.max():.2f} mm, share < 4 mm {np.mean(et < 4):.2f}")
    print(f"max rise of the hand before the grasp (online, hand body): max {f('max_rise_before_grasp_mm').max():.2f} mm, median {np.median(f('max_rise_before_grasp_mm')):.2f}")
    print(f"lift: max rise of the block cm min {f('lift_max_cm').min():.1f} median {np.median(f('lift_max_cm')):.1f}; at the end min {f('rise_end_cm').min():.1f}; hand-block distance cm max {f('hand_block_cm').max():.1f}")
D = T.read(root)
eps = sorted(D.episode_index.unique())
rows = []
for e in eps:
    g = D[D.episode_index == e]
    S, A = np.stack(g["observation.state"]), np.stack(g["action"])
    h, st = T.still(S)
    z = h[:, 2]
    close = np.nonzero(A[:, 7] < 0)[0]
    i0 = int(close[0]) if len(close) else len(z)
    pre = z[:i0] - np.minimum.accumulate(z[:i0])  # rise above the lowest height so far, before the gripper closes
    up = np.nonzero(np.diff(z[:i0]) > 0.0005)[0]
    rows.append((e, len(g), T.longest(st), 1000 * float(pre.max()) if i0 > 1 else 0.0, len(up), i0))
rows = np.array(rows)
print(f"recorded clips {len(rows)}: frames median {np.median(rows[:, 1]):.0f} ({np.median(rows[:, 1]) / 60:.1f} s), range {int(rows[:, 1].min())}-{int(rows[:, 1].max())}")
print(f"longest still run per clip (trim_plan): max {int(rows[:, 2].max())}, median {np.median(rows[:, 2]):.0f}, clips > 26: {int((rows[:, 2] > 26).sum())}")
print(f"FK hand height before the gripper closes: max rise above the lowest point so far {rows[:, 3].max():.2f} mm; frames with an upward step > 0.5 mm: {int(rows[:, 4].sum())} in {int((rows[:, 4] > 0).sum())} clips; grasp starts at frame median {np.median(rows[:, 5]):.0f}")
a = json.load(open("datasets/fanii1/toyblocks_r5/meta/info.json"))
b = json.load(open(f"{root}/meta/info.json"))
print("features equal to toyblocks_r5:", a["features"] == b["features"], "| fps", b["fps"], a["fps"], "| robot_type", b["robot_type"], a["robot_type"], "| codebase", b["codebase_version"])
if wall and ok:
    print(f"seconds per saved clip: {wall / len(ok):.1f} (whole run {wall:.0f} s incl. start-up, {len(R)} attempts)")
