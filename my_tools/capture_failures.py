"""Run scripts/rollout.py unchanged in behaviour and save a snapshot of the simulator when a policy failure starts.

Same flags as scripts/rollout.py (use --task HCIS-ToyBlocksCollection-SingleArm-v0, --seed 9000 or higher,
--eval_rounds <number of episodes>). Environment variables: CAP_DIR (output folder, default logs_r5/capture) and
CAP_VIDEO (1 = also save a 15 fps front|wrist video and a trajectory .npy per episode, default 1).

Triggers (checked every step for every env that is still running; per env, episode and trigger type at most 2 snapshots, at least
5 s apart; for misses CAP_MAX_MISS (default 2) and CAP_MISS_COOLDOWN (default 5 s) change the limit and the spacing):
  miss    the fingers closed (sum < 0.07 m after having been open) while the hand was away from the box, and 1.0 s
          later both fingers are nearly fully closed (sum < 0.004 m) and no block rose by more than 2 cm
          since the closing started: the gripper closed on nothing.
  freeze  the fingers are open (sum > 0.07 m), the hand has stayed within 3 cm of its current position for the last
          3 s, and it is not above the box.
"Away from / above the box" means the hand is outside / inside +-0.20 m (x) and +-0.16 m (y) of the box root,
measured in the box frame. A state is skipped when a block has left the table (root z < 0.25 m) or when all three
blocks are in the box (the task's own success geometry, read from the env's success termination).

The per-episode trace epNNN.npy has 31 columns (t, hand, hand in box frame, 3 blocks, 3 blocks in box frame, 2 fingers, hand yaw, 3 block yaws; the
older runs have the first 27). The snapshot (one JSON line in snapshots.jsonl plus snap_<n>.png with the front and wrist image) holds: joint
positions (9) and velocities (9), hand pose, root pose of the 3 blocks and the box relative to the env origin,
which blocks are in the box, trigger, time in the episode, seed, env, episode. The hooks only read simulator state:
they never step, render, reset or draw random numbers, so the policy's behaviour does not change. Each insertion
point must match exactly once, so a changed rollout.py fails loudly instead of recording something wrong.
"""
import json as _cj
import os as _co
from pathlib import Path as _CP

_SRC = _CP(__file__).resolve().parent.parent / "scripts" / "rollout.py"
_OUT = _CP(_co.environ.get("CAP_DIR", "logs_r5/capture"))
_VIDEO = _co.environ.get("CAP_VIDEO", "1") == "1"
_EVERY = 4  # video: 60 Hz / 4 = 15 fps
_BLOCKS = ("green_block", "blue_block", "red_block")
_OPEN, _CLOSING_START, _CLOSED = 0.07, 0.07, 0.004  # finger sums (m)
_CLOSE_WAIT, _RISE_MAX = 1.0, 0.02  # s, m
_FREEZE_WINDOW, _FREEZE_RADIUS = 3.0, 0.03  # s, m
# per env, episode and trigger type: snapshots at most _MAX, at least _COOL s apart. Misses: CAP_MAX_MISS (default 2), CAP_MISS_COOLDOWN (default 5 s)
_MAX = {"freeze": 2, "miss": int(_co.environ.get("CAP_MAX_MISS", "2"))}
_COOL = {"freeze": 5.0, "miss": float(_co.environ.get("CAP_MISS_COOLDOWN", "5.0"))}
_BOX_HALF_X, _BOX_HALF_Y = 0.20, 0.16  # "above the box" (box frame, m)
_FALLEN_Z = 0.25  # block root z below this (env frame) = left the table


class _Capture:
    def __init__(self):
        _OUT.mkdir(parents=True, exist_ok=True)
        self.n_snap_total = 0
        self.counts = {"miss": 0, "freeze": 0}
        self.skipped = {"fallen": 0, "all_in_box": 0}
        self.start()

    def start(self):
        self.step = 0
        self.video, self.rows, self.end_step = {}, {}, {}
        self.hist = {}  # env -> list of hand positions (one per step, last 3 s)
        self.closing = {}  # env -> (t_start, block z at start, max rise so far)
        self.armed = {}  # env -> fingers were open since the last closing
        self.snaps = {}  # (env, trigger) -> list of snapshot times

    # ------------------------------------------------------------------------------------------------------
    def frame(self, env, obs, done, batch, first, seed):
        import numpy as np
        import torch
        from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse

        step, self.step = self.step, self.step + 1
        t = step / 60.0
        done_np = done.cpu().numpy()
        for e in range(batch):
            if done_np[e]:
                self.end_step.setdefault(e, step)
        live = [e for e in range(batch) if not done_np[e]]
        if not live:
            return
        org = env.scene.env_origins
        robot, box = env.scene["robot"], env.scene["storage_box"].data
        hand_i = robot.body_names.index("panda_hand")
        hand_w = robot.data.body_pos_w[:, hand_i]
        blocks_w = torch.stack([env.scene[b].data.root_pos_w for b in _BLOCKS], dim=1)  # (n, 3, 3)
        hand_box = quat_apply_inverse(box.root_quat_w, hand_w - box.root_pos_w)
        n = hand_w.shape[0]
        blocks_box = quat_apply_inverse(
            box.root_quat_w.unsqueeze(1).expand(n, 3, 4).reshape(-1, 4),
            (blocks_w - box.root_pos_w.unsqueeze(1)).reshape(-1, 3),
        ).reshape(n, 3, 3)
        fingers = robot.data.joint_pos[:, -2:]
        # yaw (rad, about world z): the hand's local x axis is horizontal when the hand points down; blocks from their quaternion (w, x, y, z)
        rh = matrix_from_quat(robot.data.body_quat_w[:, hand_i])
        hand_yaw = torch.atan2(rh[:, 1, 0], rh[:, 0, 0]).unsqueeze(1)
        q = torch.stack([env.scene[b].data.root_quat_w for b in _BLOCKS], dim=1)  # (n, 3, 4)
        block_yaw = torch.atan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))
        pack = torch.cat(
            [hand_w - org, hand_box, blocks_w.reshape(n, 9) - org.repeat(1, 3), blocks_box.reshape(n, 9), fingers, hand_yaw, block_yaw], dim=1
        ).cpu().numpy()
        hand, hbox, blk, bbox, fing = (pack[:, 0:3], pack[:, 3:6], pack[:, 6:15].reshape(n, 3, 3),
                                       pack[:, 15:24].reshape(n, 3, 3), pack[:, 24:26])
        rng = self._ranges(env)
        in_box = np.all((bbox > np.array([[r[0] for r in rng]])) & (bbox < np.array([[r[1] for r in rng]])), axis=2)

        for e in live:
            fsum = float(fing[e].sum())
            above_box = abs(hbox[e, 0]) < _BOX_HALF_X and abs(hbox[e, 1]) < _BOX_HALF_Y
            h = self.hist.setdefault(e, [])
            h.append(hand[e].copy())
            if len(h) > int(_FREEZE_WINDOW * 60) + 1:
                h.pop(0)
            trigger, extra = None, {}
            # -- miss: closing away from the box, then 1 s later fully closed and nothing lifted -------------
            if fsum > _OPEN:
                self.armed[e] = True
                self.closing.pop(e, None)
            elif e in self.closing:
                t0, z0, rise = self.closing[e]
                rise = max(rise, float((blk[e, :, 2] - z0).max()))
                self.closing[e] = (t0, z0, rise)
                if t - t0 >= _CLOSE_WAIT:
                    del self.closing[e]
                    if fsum < _CLOSED and rise <= _RISE_MAX:
                        trigger, extra = "miss", {"closing_started_t": round(t0, 4)}
            elif self.armed.get(e, False) and fsum <= _CLOSING_START and not above_box:
                self.closing[e] = (t, blk[e, :, 2].copy(), 0.0)
                self.armed[e] = False
            # -- freeze: open gripper, hand still for 3 s, not above the box ------------------------------------
            if trigger is None and fsum > _OPEN and not above_box and len(h) > int(_FREEZE_WINDOW * 60):
                if float(np.linalg.norm(np.asarray(h) - hand[e], axis=1).max()) < _FREEZE_RADIUS:
                    trigger = "freeze"
            if trigger is not None:
                times = self.snaps.setdefault((e, trigger), [])
                if len(times) >= _MAX[trigger] or (times and t - times[-1] < _COOL[trigger]):
                    trigger = None
            if trigger is not None:
                if blk[e, :, 2].min() < _FALLEN_Z:
                    self.skipped["fallen"] += 1
                elif bool(in_box[e].all()):
                    self.skipped["all_in_box"] += 1
                else:
                    self.snaps[(e, trigger)].append(t)
                    extra = {**extra, "nth_of_type": len(self.snaps[(e, trigger)])}
                    self._save(env, obs, e, trigger, t, seed, first + e, in_box[e], extra, org)

        if _VIDEO and step % _EVERY == 0:
            self._video_frame(obs, pack, live, t, first)

    def _ranges(self, env):
        try:
            p = env.cfg.terminations.success.params
            return [p["x_range"], p["y_range"], p["z_range"]]
        except Exception:  # fall back to the values of toy_blocks_collection_env_cfg.py
            return [(-0.1425, 0.1332), (-0.0959, 0.0932), (0.0, 0.11)]

    def _save(self, env, obs, e, trigger, t, seed, episode, in_box, extra, org):
        import numpy as np
        from PIL import Image

        robot, box = env.scene["robot"], env.scene["storage_box"].data
        hand_i = robot.body_names.index("panda_hand")
        o = org[e]
        blocks = [env.scene[b].data for b in _BLOCKS]
        snap = {
            "id": self.n_snap_total,
            "trigger": trigger,
            "t": round(t, 4),
            "seed": seed,
            "env": e,
            "episode": episode,
            "joint_pos": robot.data.joint_pos[e].tolist(),
            "joint_vel": robot.data.joint_vel[e].tolist(),
            "hand_pos": (robot.data.body_pos_w[e, hand_i] - o).tolist(),
            "hand_quat_wxyz": robot.data.body_quat_w[e, hand_i].tolist(),
            "blocks": {b: {"pos": (d.root_pos_w[e] - o).tolist(), "quat_wxyz": d.root_quat_w[e].tolist()}
                       for b, d in zip(_BLOCKS, blocks)},
            "box": {"pos": (box.root_pos_w[e] - o).tolist(), "quat_wxyz": box.root_quat_w[e].tolist()},
            "in_box": {b: bool(v) for b, v in zip(_BLOCKS, in_box)},
            "video": f"ep{episode:03d}.mp4" if _VIDEO else None,
            **extra,
        }
        img = np.concatenate([obs[k][e, :, :, :3].cpu().numpy().astype(np.uint8) for k in ("front", "wrist")], axis=1)
        Image.fromarray(img).resize((img.shape[1] // 2, img.shape[0] // 2)).save(_OUT / f"snap_{self.n_snap_total:03d}.png")
        with (_OUT / "snapshots.jsonl").open("a") as f:
            f.write(_cj.dumps(snap) + "\n")
        self.n_snap_total += 1
        self.counts[trigger] += 1
        print(f"[capture] snapshot {snap['id']}: {trigger} env {e} episode {episode} t={t:.1f}s in_box={snap['in_box']}",
              flush=True)

    # -- optional video and trajectory per episode (same layout as my_tools/rollout_record.py) -------------------
    def _video_frame(self, obs, pack, live, t, first):
        import av
        import numpy as np

        front, wrist = (obs[k][:, ::2, ::2, :3].cpu().numpy().astype(np.uint8) for k in ("front", "wrist"))
        for e in live:
            if e not in self.video:
                c = av.open(str(_OUT / f"ep{first + e:03d}.tmp.mp4"), "w")
                s = c.add_stream("libx264", rate=15)
                s.width, s.height, s.pix_fmt, s.options = 640, 240, "yuv420p", {"crf": "26", "preset": "veryfast"}
                self.video[e], self.rows[e] = (c, s), []
            c, s = self.video[e]
            img = np.ascontiguousarray(np.concatenate([front[e], wrist[e]], axis=1))
            c.mux(s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")))
            # columns: t | hand env frame (3) | hand box frame (3) | 3 blocks env frame (9) | 3 blocks box frame (9) | fingers (2) | hand yaw | 3 block yaws (green, blue, red)
            self.rows[e].append(np.r_[t, pack[e]])

    def end_round(self, first, batch, success, done, seed):
        import numpy as np

        with (_OUT / "episodes.jsonl").open("a") as f:
            for e in range(batch):
                status = "succeeded" if success[e] else "failed" if done[e] else "aborted"
                if _VIDEO and e in self.video:
                    c, s = self.video[e]
                    c.mux(s.encode())
                    c.close()
                    (_OUT / f"ep{first + e:03d}.tmp.mp4").rename(_OUT / f"ep{first + e:03d}.mp4")
                    np.save(_OUT / f"ep{first + e:03d}.npy", np.asarray(self.rows[e], dtype=np.float32))
                f.write(_cj.dumps({"episode": first + e, "seed": seed, "env": e, "status": status,
                                   "seconds": self.end_step.get(e, self.step) / 60.0,
                                   "snapshots": sum(len(v) for (ee, _), v in self.snaps.items() if ee == e)}) + "\n")
        print(f"[capture] round done; snapshots so far {self.counts}, skipped {self.skipped}", flush=True)
        self.start()


def _insert(src, anchor, new):
    assert src.count(anchor) == 1, f"rollout.py changed, anchor found {src.count(anchor)}x: {anchor!r}"
    return src.replace(anchor, new)


_src = _SRC.read_text()
_a = "                actions = policy.get_action(policy_obs_dict).to(env.device)\n"
_src = _insert(_src, _a, "                _CAP.frame(env, policy_obs_dict, done_mask, batch, episodes_done, args_cli.seed)\n" + _a)
_a = "        rollout_log.flush()\n"
_src = _insert(_src, _a, "        _CAP.end_round(episodes_done, batch, success_mask, done_mask, args_cli.seed)\n" + _a)
_CAP = _Capture()
exec(compile(_src, str(_SRC), "exec"))
