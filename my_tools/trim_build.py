"""toyblocks_r5 = toyblocks_r4 with the long still phases cut (see trim_plan.py). Same 303 episodes, same order, no new recordings."""
import json, shutil, sys, numpy as np, pandas as pd, av
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
sys.path.insert(0, "my_tools")
import trim_plan as T
from lerobot.datasets.compute_stats import compute_episode_stats, aggregate_stats
SRC, DST = Path("datasets/fanii1/toyblocks_r4"), Path("datasets/fanii1/toyblocks_r5"); FPS = 60
CAMS = ("observation.images.front", "observation.images.wrist")

def video(job):
    src, dst, keep = job
    dst.parent.mkdir(parents=True, exist_ok=True); n = w = 0
    with av.open(str(src)) as i, av.open(str(dst), "w") as o:
        i.streams.video[0].thread_type = "AUTO"
        s = o.add_stream("libsvtav1", rate=Fraction(FPS), options={"g": "2", "crf": "24", "preset": "10", "svtav1-params": "lp=4"})
        s.width, s.height, s.pix_fmt = 640, 480, "yuv420p"; s.time_base = s.codec_context.time_base = Fraction(1, FPS)
        for f in i.decode(video=0):
            if keep[n]:
                f = f.reformat(format="yuv420p"); f.pts, f.time_base = w, Fraction(1, FPS); w += 1; o.mux(s.encode(f))
            n += 1
        o.mux(s.encode())
    assert n == len(keep) and w == keep.sum(), (src, n, len(keep), w, keep.sum())
    return f"{dst.parent.parent.name}/{dst.name} {n} -> {w}"

if __name__ == "__main__":
    assert not DST.exists(), "output exists"
    d = T.read(SRC); ep = pd.read_parquet(SRC / "meta/episodes/chunk-000/file-000.parquet").sort_values("episode_index", ignore_index=True)
    info = json.load(open(SRC / "meta/info.json")); assert (d["index"] == np.arange(len(d))).all()
    masks = [T.keep_mask(np.stack(x["observation.state"]), np.stack(x["action"])) for _, x in d.groupby("episode_index")]
    L = np.array([m.sum() for m in masks]); K = np.concatenate(masks)
    jobs = []
    for c in CAMS:
        for (ch, fi), g in ep.groupby([f"videos/{c}/chunk_index", f"videos/{c}/file_index"]):
            st = np.round(g[f"videos/{c}/from_timestamp"] * FPS).astype(int).to_numpy()
            assert (st == np.r_[0, np.cumsum(g.length)[:-1]]).all(), (c, fi)
            jobs.append((SRC / f"videos/{c}/chunk-{ch:03d}/file-{fi:03d}.mp4", DST / f"videos/{c}/chunk-{ch:03d}/file-{fi:03d}.mp4", np.concatenate([masks[e] for e in g.episode_index])))
            a = np.r_[0, np.cumsum(L[g.episode_index])]
            ep.loc[g.index, f"videos/{c}/from_timestamp"] = a[:-1] / FPS; ep.loc[g.index, f"videos/{c}/to_timestamp"] = a[1:] / FPS
    with ProcessPoolExecutor(4) as p:
        for r in p.map(video, jobs): print(r, flush=True)
    n = d[K].reset_index(drop=True); types = d.dtypes
    n["index"] = np.arange(len(n)); n["frame_index"] = np.concatenate([np.arange(l) for l in L]); n["timestamp"] = (n["frame_index"] / FPS)
    n = n.astype({c: types[c] for c in ("index", "frame_index", "timestamp")})
    import pyarrow as pa, pyarrow.parquet as pq
    f0 = sorted(SRC.glob("data/**/*.parquet")); assert len(f0) == 1
    (DST / "data/chunk-000").mkdir(parents=True); pq.write_table(pa.Table.from_pandas(n, schema=pq.read_schema(f0[0]), preserve_index=False), DST / "data/chunk-000/file-000.parquet")
    ep["length"] = L; ep["dataset_to_index"] = np.cumsum(L); ep["dataset_from_index"] = np.cumsum(L) - L
    num = {k: v for k, v in info["features"].items() if v["dtype"] != "video"}; stats = []
    cols = {c: [] for c in ep.columns if c.startswith("stats/") and c.split("/")[1] in num}
    for e, x in n.groupby("episode_index"):
        s = compute_episode_stats({k: (np.stack(x[k]) if v["shape"] != [1] else x[k].to_numpy()) for k, v in num.items()}, num); stats.append(s)
        for c in cols: _, k, q = c.split("/"); cols[c].append(np.asarray(s[k][q]))
    for c, v in cols.items(): ep[c] = v
    allst = json.load(open(SRC / "meta/stats.json"))     # image statistics are not used by SmolVLA (identity) and stay as sampled from r4
    allst.update({k: {q: np.asarray(v).tolist() for q, v in s.items()} for k, s in aggregate_stats(stats).items()})
    (DST / "meta/episodes/chunk-000").mkdir(parents=True)
    es = pq.read_schema(SRC / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(pa.Table.from_pandas(ep, schema=es, preserve_index=False), DST / "meta/episodes/chunk-000/file-000.parquet")
    json.dump(allst, open(DST / "meta/stats.json", "w"), indent=4); shutil.copy(SRC / "meta/tasks.parquet", DST / "meta/tasks.parquet")
    info["total_frames"] = int(L.sum()); json.dump(info, open(DST / "meta/info.json", "w"), indent=4)
    # checks: every sampled frame must equal its source frame, read through the normal loader
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    a, b = LeRobotDataset("fanii1/toyblocks_r4", root=SRC), LeRobotDataset("fanii1/toyblocks_r5", root=DST); old = np.nonzero(K)[0]
    assert len(b) == len(old) == L.sum() and b.meta.total_episodes == 303; worst = 0
    for i in np.unique(np.r_[np.linspace(0, len(b) - 1, 120).astype(int), ep.dataset_from_index[::10], ep.dataset_to_index[::10] - 1]):
        x, y = a[int(old[i])], b[int(i)]
        assert (x["action"] - y["action"]).abs().max() < 1e-6 and (x["observation.state"] - y["observation.state"]).abs().max() < 1e-6 and x["task"] == y["task"] and x["episode_index"] == y["episode_index"], i
        for c in CAMS: worst = max(worst, float((x[c] - y[c]).abs().mean()))
    assert worst < .02, worst
    print(f"OK {len(a)} -> {len(b)} frames, worst mean image difference {worst:.4f}")
