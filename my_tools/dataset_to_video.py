"""dataset_to_video.py <dataset root> <repo_id> <episode> <out.mp4> [every=4]: front | wrist video (60/every fps) of one episode."""
import sys
import av
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root, repo, ep, out = sys.argv[1:5]
every = int(sys.argv[5]) if len(sys.argv) > 5 else 4
d = LeRobotDataset(repo, root=root)
m = d.meta.episodes[int(ep)]
a, b = int(m["dataset_from_index"]), int(m["dataset_to_index"])
c = av.open(out, "w")
s = c.add_stream("libx264", rate=60 // every)
s.width, s.height, s.pix_fmt, s.options = 640, 240, "yuv420p", {"crf": "26", "preset": "veryfast"}
for i in range(a, b, every):
    x = d[i]
    img = np.concatenate([(x[k][:, ::2, ::2].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                          for k in ("observation.images.front", "observation.images.wrist")], axis=1)
    c.mux(s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24")))
c.mux(s.encode())
c.close()
print("wrote", out, (b - a) // every, "frames")
