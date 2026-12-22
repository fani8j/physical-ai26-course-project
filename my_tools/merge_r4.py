"""toyblocks_r4 = toyblocks_r2 + recovery demos with distance-based timing (v2), in the same mix as toyblocks_r3
(61 with one block left, 43 with two, 12 with three), so that r3 and r4 differ only in the demo timing. Drops recovery demos with a faulty start:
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
WANT = {1: 61, 2: 43, 3: 12}
good = []  # (dataset, episode, blocks left)
names = [n for n in ("toyblocks_rec2_local", "toyblocks_rec2_local_b", "toyblocks_rec2_local_c", "toyblocks_rec2_hucen", "toyblocks_rec2_hucen_b") if (R / n / "meta/info.json").exists()]
for name in names:
    d = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{R / name}/data/**/*.parquet", recursive=True))).sort_values(["episode_index", "frame_index"])
    nbad = 0
    for e, x in d.groupby("episode_index"):
        s = np.stack(x["observation.state"]); closed = int((s[:60, 7] + s[:60, 8] < .004).sum())
        mv = max(100 * np.linalg.norm(np.stack(x[f"object_position.{b}_block"])[:60] - np.stack(x[f"object_position.{b}_block"])[0], axis=1).max() for b in ("green", "blue", "red"))
        if mv > 1 or closed < 15: nbad += 1; print(f"{name}: faulty ep {e}: block moved {mv:.1f} cm, closed frames {closed}")
        else: good.append((name, int(e), 1 if len(x) < 1150 else 2 if len(x) < 1950 else 3))
    print(name, "episodes", d.episode_index.nunique(), "faulty", nbad, flush=True)
rng = np.random.default_rng(0); keep = []
for k, n in WANT.items():
    c = [g for g in good if g[2] == k]; print(f"{k} block(s) left: clean {len(c)}, wanted {n}")
    keep += [c[i] for i in rng.permutation(len(c))[:n]]
parts = []
for name in names:
    src = LeRobotDataset(f"fanii1/{name}", root=R / name); k = {e for m, e, _ in keep if m == name}
    parts.append(delete_episodes(src, [e for e in range(src.meta.total_episodes) if e not in k], output_dir=R / f"{name}_clean", repo_id=f"fanii1/{name}_clean"))
    print(name, "kept", len(k), flush=True)
r2 = LeRobotDataset("fanii1/toyblocks_r2", root=R / "toyblocks_r2")
m = merge_datasets([r2, *parts], output_repo_id="fanii1/toyblocks_r4", output_dir=R / "toyblocks_r4")
m = LeRobotDataset("fanii1/toyblocks_r4", root=R / "toyblocks_r4")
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
