"""aim_montage.py <dataset root> <repo_id> <out.mp4> <n clips>: one video, n clips one after another (front | wrist, 15 fps), caption from meta/aim_source.jsonl."""
import json
import sys

import av
import numpy as np
from PIL import Image, ImageDraw
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root, repo, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
d = LeRobotDataset(repo, root=root)
rows = {r["dataset_episode"]: r for r in map(json.loads, open(f"{root}/meta/aim_source.jsonl")) if r["dataset_episode"] is not None}
sel = [e for e in sorted(rows)]
step = max(1, len(sel) // n)
sel = sel[::step][:n]
c = av.open(out, "w")
s = c.add_stream("libx264", rate=15)
s.width, s.height, s.pix_fmt, s.options = 640, 264, "yuv420p", {"crf": "26", "preset": "veryfast"}
for e in sel:
    m = d.meta.episodes[e]
    r = rows[e]
    cap = f"clip {e} scenario {r['scenario']} ({r['next_block']}) offset {r['offset_cm']} cm at {r['offset_angle_deg']:.0f} deg, start {r['height_cm']} cm above, yaw err {r['yaw_error_rad']} rad"
    for i in range(int(m["dataset_from_index"]), int(m["dataset_to_index"]), 4):
        x = d[i]
        img = np.concatenate([(x[k][:, ::2, ::2].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for k in ("observation.images.front", "observation.images.wrist")], axis=1)
        pic = Image.new("RGB", (640, 264), (0, 0, 0))
        pic.paste(Image.fromarray(img), (0, 24))
        ImageDraw.Draw(pic).text((4, 6), cap, fill=(255, 255, 255))
        c.mux(s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(np.asarray(pic)), format="rgb24")))
c.mux(s.encode())
c.close()
print("wrote", out, "clips", sel)
