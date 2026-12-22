"""toyblocks_r7 = all parts re-collected with the green grasp target 1 cm forward (my_tools/green_target.py), in the same counts as toyblocks_r6:
  187 normal demos (of 192, random), 116 recovery demos (61 / 43 / 12 with one / two / three blocks left, as merge_r4.py; demos with a faulty start dropped),
  up to 401 aim clips (filters as merge_r6.py, then random; 389 pass, so all are used), 64 miss corrections and 22 freeze corrections (random), so r7 vs r6 differs mainly in the grasp target.
Inputs are the *_trim datasets made by trim_dataset.py (pauses cut; episodes keep their index) with meta/exclude.json from check_new_clips.py for aim and corrections.
Faulty recovery starts and the blocks-left class are computed on the trimmed data (start frames are never cut, the class = number of blocks lifted).
Usage: .venv/bin/python my_tools/merge_r7.py [--dry-run]. Refuses to overwrite the output. Same merge, re-encoding and checks as merge_r6.py."""
import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "my_tools")
import trim_plan as T

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="toyblocks_r7")
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
R = Path("datasets/fanii1")
OUT = R / a.out
assert a.dry_run or not OUT.exists(), f"{OUT} exists"
rng = np.random.default_rng(0)
NORMAL, RECOVERY = "toyblocks_r7_normal_trim", "toyblocks_r7_recovery_trim"
AIM = ["toyblocks_r7_aim_a_9901_trim", "toyblocks_r7_aim_a_9902_trim", "toyblocks_r7_aim_a_9903_trim", "toyblocks_r7_aim_b_9921_trim"]
MISS = ["toyblocks_r7_corr_miss_hc_9911_trim", "toyblocks_r7_corr_miss_pc_trim"]
FREEZE = ["toyblocks_r7_corr_freeze_9811_trim"]
N_NORMAL, WANT_REC, N_AIM, N_MISS, N_FREEZE = 187, {1: 61, 2: 43, 3: 12}, 401, 64, 22


def rows(name, fname):
    p = R / name / "meta" / fname
    return [json.loads(line) for line in open(p)] if p.exists() else []


def excluded(name):
    p = R / name / "meta/exclude.json"
    return set(json.load(open(p))) if p.exists() else set()


def pick(pool, n, what):
    assert len(pool) >= n, f"{what}: only {len(pool)} < {n}"
    sel = {pool[i] for i in rng.permutation(len(pool))[:n]}
    print(f"{what}: random {n} of {len(pool)}")
    return sel


keep = {}
# normal demos
n_ep = json.load(open(R / NORMAL / "meta/info.json"))["total_episodes"]
sel = pick([(NORMAL, e) for e in range(n_ep)], N_NORMAL, "normal")
keep[NORMAL] = sorted(e for _, e in sel)
# recovery demos: faulty start (a block moved > 1 cm in the first second, or the empty gripper closed < 15 frames) dropped, then the mix by blocks left
d = T.read(R / RECOVERY)
cls = {1: [], 2: [], 3: []}
nbad = 0
for e, x in d.groupby("episode_index"):
    s = np.stack(x["observation.state"])
    closed = int((s[:60, 7] + s[:60, 8] < .004).sum())
    P = {b: np.stack(x[f"object_position.{b}_block"]) for b in ("green", "blue", "red")}
    mv = max(100 * np.linalg.norm(P[b][:60] - P[b][0], axis=1).max() for b in P)
    lifted = int(sum((P[b][:, 2].max() - P[b][0, 2]) > .03 for b in P))
    if mv > 1 or closed < 15 or lifted not in cls:
        nbad += 1
        continue
    cls[lifted].append(int(e))
print(f"recovery: {nbad} faulty starts dropped; available by blocks left", {k: len(v) for k, v in cls.items()})
keep[RECOVERY] = sorted(e for k, n in WANT_REC.items() for _, e in pick([(RECOVERY, e) for e in cls[k]], n, f"recovery, {k} left"))
# aim clips: as merge_r6.py (err at block-top height <= 4 mm, rise before the grasp <= 15 mm, block held), minus exclude.json, then random N_AIM
pool = []
for name in AIM:
    allr = [r for r in rows(name, "aim_source.jsonl") if r["success"] and r["dataset_episode"] is not None]
    good = [r["dataset_episode"] for r in allr if (r["err_at_top_mm"] is None or r["err_at_top_mm"] <= 4.0) and r["max_rise_before_grasp_mm"] <= 15.0 and r["held"]]
    ex = excluded(name)
    print(f"{name}: saved {len(allr)}, pass filters {len(good)}, excluded by checks {len(set(good) & ex)}")
    pool += [(name, e) for e in good if e not in ex]
sel = pick(pool, min(N_AIM, len(pool)), "aim")  # 389 pass filters + checks (r6 had 401): all are used
for name in AIM:
    keep[name] = sorted(e for nm, e in sel if nm == name)
# corrections: every successful one, minus exclude.json, then random per trigger type
for names, n, what in ((MISS, N_MISS, "miss corrections"), (FREEZE, N_FREEZE, "freeze corrections")):
    pool = []
    for name in names:
        allr = [r["dataset_episode"] for r in rows(name, "corrections_source.jsonl") if r["success"] and r["dataset_episode"] is not None]
        ex = excluded(name)
        print(f"{name}: saved {len(allr)}, excluded by checks {len(set(allr) & ex)}")
        pool += [(name, e) for e in allr if e not in ex]
    sel = pick(pool, n, what)
    for name in names:
        keep[name] = sorted(e for nm, e in sel if nm == name)
print("kept episodes:", {k: len(v) for k, v in keep.items()}, "total", sum(map(len, keep.values())))
json.dump(keep, open(R / f"{a.out}_selection.json", "w"), indent=1)
if a.dry_run:
    sys.exit(0)

from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets
import lerobot.datasets.dataset_tools as dt
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# keep the recorder's key-frame spacing (2) and a lower crf when episodes are dropped (as merge_r4.py / merge_r6.py)
_f = inspect.getsource(dt._keep_episodes_from_video_with_av)
_a = "v_out = out.add_stream(vcodec, rate=fps_fraction)"
assert _f.count(_a) == 1
exec(_f.replace(_a, _a[:-1] + ', options={"g": "2", "crf": "24", "preset": "10"})'), dt.__dict__)

parts, ref = [], None
for name, eps in keep.items():
    if not eps:
        continue
    src = LeRobotDataset(f"fanii1/{name}", root=R / name)
    if ref is None:
        ref = src
    assert src.meta.fps == ref.meta.fps and src.meta.robot_type == ref.meta.robot_type and src.features == ref.features, f"{name}: features/fps/robot_type differ"
    drop = [e for e in range(src.meta.total_episodes) if e not in set(eps)]
    parts.append(delete_episodes(src, drop, output_dir=R / f"{name}_clean", repo_id=f"fanii1/{name}_clean") if drop else src)
    print(name, "kept", len(eps), "of", src.meta.total_episodes, flush=True)
merge_datasets(parts, output_repo_id=f"fanii1/{a.out}", output_dir=OUT)
m = LeRobotDataset(f"fanii1/{a.out}", root=OUT)
assert m.meta.total_episodes == sum(p.meta.total_episodes for p in parts) == sum(map(len, keep.values()))
assert m.meta.total_frames == sum(p.meta.total_frames for p in parts)
assert m.meta.fps == ref.meta.fps and m.meta.robot_type == ref.meta.robot_type and m.features == ref.features
off = 0  # spot check: merged frames equal the source frames
for src in parts:
    for k in np.linspace(0, len(src) - 1, 8).astype(int):
        x, y = src[int(k)], m[off + int(k)]
        assert (x["action"] - y["action"]).abs().max() < 1e-6 and x["task"] == y["task"]
        for c in ("front", "wrist"):
            assert (x[f"observation.images.{c}"] - y[f"observation.images.{c}"]).abs().mean() < .02, (src.repo_id, k, c)
    off += len(src)
print("OK", m.meta.total_episodes, "episodes", m.meta.total_frames, "frames")
