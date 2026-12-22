"""trim_check.py <dataset name> [n clips]: what trim_plan.keep_mask would do to the first n episodes of datasets/fanii1/<name>, compared with toyblocks_r5's own trimmed data.
Reports per episode: frames before -> after, longest still run before -> after (trim_plan.still), whether every frame around the gripper command changes
(15 before, 30 after) is kept, and the largest joint-target step between consecutive frames (|d action[:7]|, rad) before and after, against the
distribution of the same number in the r5 episodes (r5 is trimmed the same way). Needs no GPU."""
import sys

import numpy as np

sys.path.insert(0, "my_tools")
import trim_plan as T

name, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10


def eps(root, limit=None):
    d = T.read(root)
    for e, x in d.groupby("episode_index"):
        if limit is not None and e >= limit:
            break
        yield e, np.stack(x["observation.state"]), np.stack(x["action"])


def jump(A):
    return float(np.abs(np.diff(A[:, :7], axis=0)).max())


r5 = np.array([jump(A) for _, S, A in eps("datasets/fanii1/toyblocks_r5")])
print(f"toyblocks_r5 (already trimmed): max joint-target step per episode, median {np.median(r5):.3f} rad, 95% {np.percentile(r5, 95):.3f}, max {r5.max():.3f}")
rows = []
for e, S, A in eps(f"datasets/fanii1/{name}", n):
    k = T.keep_mask(S, A)
    g = A[:, 7] < 0
    ch = np.nonzero(g[1:] != g[:-1])[0] + 1
    kept_around = all(k[max(0, c - T.PRE):c + T.POST].all() for c in ch)
    h, st = T.still(S)
    _, st2 = T.still(S[k])
    rows.append((e, len(S), int(k.sum()), T.longest(st), T.longest(st2), kept_around, jump(A), jump(A[k])))
    print(f"ep {e}: frames {len(S)} -> {int(k.sum())}, longest still {T.longest(st)} -> {T.longest(st2)}, closing/opening frames all kept: {kept_around}, max joint-target step {jump(A):.3f} -> {jump(A[k]):.3f} rad")
x = np.array([(r[6], r[7]) for r in rows])
print(f"{len(rows)} clips: frames {sum(r[1] for r in rows)} -> {sum(r[2] for r in rows)}; longest still after the trim max {max(r[4] for r in rows)}; closing kept in {sum(r[5] for r in rows)}/{len(rows)}; "
      f"max joint-target step after the trim: median {np.median(x[:, 1]):.3f}, max {x[:, 1].max():.3f} (r5 max {r5.max():.3f}, r5 95% {np.percentile(r5, 95):.3f})")
