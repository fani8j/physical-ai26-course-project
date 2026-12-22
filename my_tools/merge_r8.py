"""toyblocks_r8 = toyblocks_r7 (all episodes) + every successful r7-failure correction (toyblocks_r8_corr_trim: corrections from r7
capture snapshots, seeds 9601-9606, green target as r7) that passes check_new_clips.py (meta/exclude.json).
Usage: .venv/bin/python my_tools/merge_r8.py. Refuses to overwrite the output. Same re-encoding and checks as merge_r7.py."""
import inspect, json, sys
from pathlib import Path
import numpy as np
import os
R = Path("datasets/fanii1"); OUT = R / os.environ.get("R8_OUT", "toyblocks_r8"); BASE = os.environ.get("R8_BASE", "toyblocks_r7"); CORR = os.environ.get("R8_CORR", "toyblocks_r8_corr_trim")
assert not OUT.exists(), f"{OUT} exists"
from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets
import lerobot.datasets.dataset_tools as dt
from lerobot.datasets.lerobot_dataset import LeRobotDataset
_f = inspect.getsource(dt._keep_episodes_from_video_with_av)
_a = "v_out = out.add_stream(vcodec, rate=fps_fraction)"
assert _f.count(_a) == 1
exec(_f.replace(_a, _a[:-1] + ', options={"g": "2", "crf": "24", "preset": "10"})'), dt.__dict__)
base = LeRobotDataset(f"fanii1/{BASE}", root=R / BASE)
src = LeRobotDataset(f"fanii1/{CORR}", root=R / CORR)
ex = set(json.load(open(R / CORR / "meta/exclude.json")))
drop = sorted(ex)
print(f"{CORR}: {src.meta.total_episodes} episodes, excluded by checks {len(drop)} {drop}")
assert src.features == base.features and src.meta.fps == base.meta.fps and src.meta.robot_type == base.meta.robot_type
corr = delete_episodes(src, drop, output_dir=R / f"{CORR}_clean", repo_id=f"fanii1/{CORR}_clean") if drop else src
parts = [base, corr]
merge_datasets(parts, output_repo_id=f"fanii1/{OUT.name}", output_dir=OUT)
m = LeRobotDataset(f"fanii1/{OUT.name}", root=OUT)
assert m.meta.total_episodes == sum(p.meta.total_episodes for p in parts)
assert m.meta.total_frames == sum(p.meta.total_frames for p in parts)
assert m.features == base.features
off = 0
for p in parts:
    for k in np.linspace(0, len(p) - 1, 8).astype(int):
        x, y = p[int(k)], m[off + int(k)]
        assert (x["action"] - y["action"]).abs().max() < 1e-6 and x["task"] == y["task"]
        for c in ("front", "wrist"):
            assert (x[f"observation.images.{c}"] - y[f"observation.images.{c}"]).abs().mean() < .02, (p.repo_id, k, c)
    off += len(p)
print("corrections added", corr.meta.total_episodes)
print("OK", m.meta.total_episodes, "episodes", m.meta.total_frames, "frames")
