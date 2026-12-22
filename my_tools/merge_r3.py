"""toyblocks_r3 = toyblocks_r2 + the clean recovery demos. Drops recovery demos with a faulty start:
a block moved > 1 cm in the first second, or the empty gripper was closed for < 15 recorded frames."""
import glob, numpy as np, pandas as pd
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import delete_episodes, merge_datasets
import inspect, lerobot.datasets.dataset_tools as dt
# The library re-encodes with a key frame every ~320 frames and crf 35; keep the recorder's key-frame spacing (2) and a
# lower crf than the recorder's 30, so frames stay fast to load and nearly identical.
_f = inspect.getsource(dt._keep_episodes_from_video_with_av); _a = "v_out = out.add_stream(vcodec, rate=fps_fraction)"
assert _f.count(_a) == 1
exec(_f.replace(_a, _a[:-1] + ', options={"g": "2", "crf": "24", "preset": "10"})'), dt.__dict__)
R = Path("datasets/fanii1")
def cleaned(name):
    rec = R / name
    d = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{rec}/data/**/*.parquet", recursive=True)))
    bad, done = [], {}
    for e, x in d.groupby("episode_index"):
        s = np.stack(x["observation.state"]); closed = int((s[:60, 7] + s[:60, 8] < .004).sum())
        mv = max(100 * np.linalg.norm(v[60] - v[0]) for v in (np.stack(x[f"object_position.{b}_block"]) for b in ("green", "blue", "red")))
        g = len(x)  # 855 / 1665 / 2475 frames = 1 / 2 / 3 blocks left
        if mv > 1 or closed < 15: bad.append(int(e)); print(f"{name}: drop ep {e}: block moved {mv:.1f} cm, closed frames {closed}")
        else: done[g] = done.get(g, 0) + 1
    src = LeRobotDataset(f"fanii1/{name}", root=rec)
    print(name, "episodes", src.meta.total_episodes, "dropped", len(bad), "kept by length", done, flush=True)
    return delete_episodes(src, bad, output_dir=R / f"{name}_clean", repo_id=f"fanii1/{name}_clean") if bad else src
parts = [cleaned("toyblocks_rec_local"), cleaned("toyblocks_rec_hucen")]
r2 = LeRobotDataset("fanii1/toyblocks_r2", root=R / "toyblocks_r2")
m = merge_datasets([r2, *parts], output_repo_id="fanii1/toyblocks_r3", output_dir=R / "toyblocks_r3")
m = LeRobotDataset("fanii1/toyblocks_r3", root=R / "toyblocks_r3")
assert m.meta.total_episodes == sum(p.meta.total_episodes for p in [r2, *parts])
assert m.meta.total_frames == sum(p.meta.total_frames for p in [r2, *parts])
for i in (0, r2.meta.total_frames - 1, r2.meta.total_frames, len(m) - 1): print(i, m[i]["task"], tuple(m[i]["observation.images.front"].shape))
# spot check: merged frames equal the source frames
off = 0
for src in [r2, *parts]:
    for k in np.linspace(0, len(src) - 1, 8).astype(int):
        a, b = src[int(k)], m[off + int(k)]
        assert (a["action"] - b["action"]).abs().max() < 1e-6 and a["task"] == b["task"]
        for c in ("front", "wrist"):
            assert (a[f"observation.images.{c}"] - b[f"observation.images.{c}"]).abs().mean() < .02, (src.repo_id, k, c)
    off += len(src)
print("OK", m.meta.total_episodes, "episodes", m.meta.total_frames, "frames")
