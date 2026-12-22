"""toyblocks_r6 = toyblocks_r5 + aim clips (generate_aim.py) + optionally correction demos (generate_corrections.py).
Usage: .venv/bin/python my_tools/merge_r6.py --aim toyblocks_aim_a,toyblocks_aim_b [--corr toyblocks_corr_a,...] [--out toyblocks_r6]
                                             [--max-err-top-mm 4] [--max-rise-mm 3] [--n-aim N] [--n-corr N] [--dry-run]
Same method and checks as merge_r4.py: faulty clips are dropped first (episodes are deleted with LeRobot's delete_episodes, re-encoding the videos with the
recorder's key-frame spacing), the rest is merged with merge_datasets, then the counts, the features, fps and robot type and spot-checked frames are compared.
Filters of aim clips (from meta/aim_source.jsonl, per saved episode): horizontal error at block-top height <= --max-err-top-mm (default 4), rise of the hand
before the grasp <= --max-rise-mm (default 15; contact jitter is 2-10 mm), block held at the end. Correction demos: every saved episode (rows with success in meta/corrections_source.jsonl).
Refuses to overwrite an existing output. --dry-run only prints what would be kept."""
import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--aim", default="")
ap.add_argument("--corr", default="")
ap.add_argument("--out", default="toyblocks_r6")
ap.add_argument("--base", default="toyblocks_r5")
ap.add_argument("--max-err-top-mm", type=float, default=4.0)
ap.add_argument("--max-rise-mm", type=float, default=15.0)
ap.add_argument("--n-aim", type=int, default=0, help="keep at most this many aim clips (random, seed 0); 0 = all")
ap.add_argument("--n-corr", type=int, default=0)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
R = Path("datasets/fanii1")
OUT = R / a.out
assert a.dry_run or not OUT.exists(), f"{OUT} exists"

rng = np.random.default_rng(0)


def rows(name, fname):
    p = R / name / "meta" / fname
    return [json.loads(line) for line in open(p)] if p.exists() else []


keep = {}  # dataset name -> set of episode indices to keep
for name in [n for n in a.aim.split(",") if n]:
    allr = [r for r in rows(name, "aim_source.jsonl") if r["success"] and r["dataset_episode"] is not None]
    good = [r for r in allr if (r["err_at_top_mm"] is None or r["err_at_top_mm"] <= a.max_err_top_mm) and r["max_rise_before_grasp_mm"] <= a.max_rise_mm and r["held"]]
    print(f"{name}: saved {len(allr)}, kept after the filters {len(good)} (err at top > {a.max_err_top_mm} mm: {sum(r['err_at_top_mm'] is not None and r['err_at_top_mm'] > a.max_err_top_mm for r in allr)}, "
          f"rise > {a.max_rise_mm} mm: {sum(r['max_rise_before_grasp_mm'] > a.max_rise_mm for r in allr)})")
    keep[name] = [r["dataset_episode"] for r in good]
for name in [n for n in a.corr.split(",") if n]:
    allr = [r for r in rows(name, "corrections_source.jsonl") if r["success"] and r["dataset_episode"] is not None]
    keep[name] = [r["dataset_episode"] for r in allr]
    print(f"{name}: correction demos {len(keep[name])}")
for kind, n, names in (("aim", a.n_aim, a.aim), ("corr", a.n_corr, a.corr)):
    if n:
        pool = [(nm, e) for nm in names.split(",") if nm for e in keep[nm]]
        sel = {pool[i] for i in rng.permutation(len(pool))[:n]}
        for nm in names.split(","):
            if nm:
                keep[nm] = [e for e in keep[nm] if (nm, e) in sel]
        print(f"{kind}: random {len(sel)} of {len(pool)} clips kept")
for name in keep:  # meta/exclude.json is written by check_new_clips.py (still run > 26 frames, action step > 0.39 rad, block pushed > 5 mm before the grasp)
    x = R / name / "meta/exclude.json"
    if x.exists():
        bad = set(json.load(open(x))); n0 = len(keep[name]); keep[name] = [e for e in keep[name] if e not in bad]; print(f"{name}: {n0 - len(keep[name])} more excluded by exclude.json")
print("kept episodes:", {k: len(v) for k, v in keep.items()})
if a.dry_run:
    sys.exit(0)

from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets
import lerobot.datasets.dataset_tools as dt
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# The library re-encodes with a key frame every ~320 frames and crf 35; keep the recorder's key-frame spacing (2) and a lower crf (as merge_r4.py).
_f = inspect.getsource(dt._keep_episodes_from_video_with_av)
_a = "v_out = out.add_stream(vcodec, rate=fps_fraction)"
assert _f.count(_a) == 1
exec(_f.replace(_a, _a[:-1] + ', options={"g": "2", "crf": "24", "preset": "10"})'), dt.__dict__)

base = LeRobotDataset(f"fanii1/{a.base}", root=R / a.base)
parts = []
for name, eps in keep.items():
    if not eps:
        continue
    src = LeRobotDataset(f"fanii1/{name}", root=R / name)
    assert src.meta.fps == base.meta.fps and src.meta.robot_type == base.meta.robot_type and src.features == base.features, f"{name}: features/fps/robot_type differ from {a.base}"
    drop = [e for e in range(src.meta.total_episodes) if e not in set(eps)]
    parts.append(delete_episodes(src, drop, output_dir=R / f"{name}_clean", repo_id=f"fanii1/{name}_clean") if drop else src)
    print(name, "kept", len(eps), "of", src.meta.total_episodes, flush=True)
m = merge_datasets([base, *parts], output_repo_id=f"fanii1/{a.out}", output_dir=OUT)
m = LeRobotDataset(f"fanii1/{a.out}", root=OUT)
assert m.meta.total_episodes == sum(p.meta.total_episodes for p in [base, *parts])
assert m.meta.total_frames == sum(p.meta.total_frames for p in [base, *parts])
assert m.meta.fps == base.meta.fps and m.meta.robot_type == base.meta.robot_type and m.features == base.features
for i in (0, base.meta.total_frames - 1, base.meta.total_frames, len(m) - 1):
    print(i, m[i]["task"], tuple(m[i]["observation.images.front"].shape))
off = 0  # spot check: merged frames equal the source frames
for src in [base, *parts]:
    for k in np.linspace(0, len(src) - 1, 8).astype(int):
        x, y = src[int(k)], m[off + int(k)]
        assert (x["action"] - y["action"]).abs().max() < 1e-6 and x["task"] == y["task"]
        for c in ("front", "wrist"):
            assert (x[f"observation.images.{c}"] - y[f"observation.images.{c}"]).abs().mean() < .02, (src.repo_id, k, c)
    off += len(src)
print("OK", m.meta.total_episodes, "episodes", m.meta.total_frames, "frames; added", sum(p.meta.total_episodes for p in parts), "episodes,", sum(p.meta.total_frames for p in parts), "frames")
