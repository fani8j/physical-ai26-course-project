"""Make SYNTHETIC MISS SNAPSHOTS ("miss on purpose", DART style): scripts/datagen/generate.py (unmodified, nothing is recorded) with
the scripted expert's first GREEN grasp aimed short on purpose, so the gripper closes on (or next to) nothing, often shoving or turning
the block. When the capture rule of my_tools/capture_failures.py says "miss", the state is saved in exactly that snapshot format
(snapshots.jsonl + snap_<n>.png), so my_tools/generate_corrections.py (CORR_SNAPSHOTS=<MISS_DIR> CORR_ONLY=miss) can restore it and
record the expert's recovery.

Same flags as generate.py (--task, --num_envs, --seed, --headless, --enable_cameras, --device cuda); --num_demos = num_envs * rounds
(no --record). Seeds must be >= 9000. Environment variables:
  MISS_DIR      output folder (default logs_r8/miss_snaps)
  MISS_BASE     "dx,dy" metres, the expert's normal green grasp offset the deviation is added to (default "-0.005,0.0", our data's value)
  MISS_DY       "lo,hi" metres, uniform deviation in y added to MISS_BASE, drawn PER ENV (default "-0.020,-0.011"; -y = short)
  MISS_DX       "lo,hi" metres, uniform deviation in x (default "-0.004,0.004")
  MISS_TIMEOUT  seconds of sim time after which a round ends (default 25)
Design: the state machine reads _GRASP_XY_OFFSET_PER_OBJECT["green_block"] as (dx, dy) and does anchor[:, 0] += dx, so at every round start
the dict entry is replaced by a pair of (num_envs,) tensors: every env gets its own offset (more offsets per round than one global value).
The offset only matters for the green grasp (the first block). The trigger is the capture rule, applied to the first closing only:
the fingers close after having been open while the hand is away from the box (finger sum <= 0.07 m); 1.0 s later the sum is < 0.004 m
and no block rose more than 2 cm -> "miss" (snapshot, env done). Any other outcome after 1.0 s is "grasped" (no snapshot, env done).
A round ends when every env is resolved, or after MISS_TIMEOUT s (unresolved envs count as "timeout"), or when generate.py aborts it
(a task object fell off the table). Lines "MISS_SEEDLOG ..." in the log give per env: seed, round, episode, offset and outcome, and how far
the green block moved (cm) and turned (deg) from its start pose and from the start of the closing; "MISS_SUMMARY ..." gives one line per round.
Snapshot extras: miss_dx, miss_dy (the absolute offset used), round, green_shift_cm / green_turn_deg (start of the closing to the snapshot),
green_shift0_cm / green_turn0_deg (episode start to the snapshot). Positions are relative to the env origin, as in capture_failures.py.
"""
import json as _cj
import os as _ro
import sys as _cs
from pathlib import Path as _RP

_SRC = _RP(__file__).resolve().parent.parent / "scripts" / "datagen" / "generate.py"
_OUT = _RP(_ro.environ.get("MISS_DIR", "logs_r8/miss_snaps"))
_BASE = tuple(float(v) for v in _ro.environ.get("MISS_BASE", "-0.005,0.0").split(","))
_DY = tuple(float(v) for v in _ro.environ.get("MISS_DY", "-0.020,-0.011").split(","))
_DX = tuple(float(v) for v in _ro.environ.get("MISS_DX", "-0.004,0.004").split(","))
_TIMEOUT = float(_ro.environ.get("MISS_TIMEOUT", "25"))
_BLOCKS = ("green_block", "blue_block", "red_block")
_OPEN, _CLOSING_START, _CLOSED = 0.07, 0.07, 0.004  # finger sums (m), as capture_failures.py
_CLOSE_WAIT, _RISE_MAX = 1.0, 0.02  # s, m
_BOX_HALF_X, _BOX_HALF_Y = 0.20, 0.16
_FALLEN_Z = 0.25


def _argv_val(name, default, cast=int):
    for i, a in enumerate(_cs.argv):
        if a == name and i + 1 < len(_cs.argv):
            return cast(_cs.argv[i + 1])
        if a.startswith(name + "="):
            return cast(a.split("=", 1)[1])
    return default


_SEED = _argv_val("--seed", None)
assert _SEED is not None and _SEED >= 9000, "pass --seed >= 9000 (seeds below 9000 are reserved)"
assert len(_DY) == 2 and len(_DX) == 2 and len(_BASE) == 2, "MISS_DY / MISS_DX / MISS_BASE need 'a,b'"
assert "--record" not in _cs.argv, "this tool writes snapshots only; do not pass --record"
_OUT.mkdir(parents=True, exist_ok=True)

_HOOK = r'''
import math
import simulator.datagen.state_machine.toy_blocks_collection as _tb


class _MissStateMachine(ToyBlocksCollectionStateMachine):
    def __init__(self):
        super().__init__()
        self._round = -1
        self._n_snap = sum(1 for _ in (_OUT / "snapshots.jsonl").open()) if (_OUT / "snapshots.jsonl").exists() else 0
        self._off = None
        self._t = 0
        self._finished, self._env = True, None

    def reset(self):
        if self._off is not None and not self._finished and self._env is not None:  # generate.py aborted the round (a block fell)
            self._finish_round(self._env, self._t / 60.0, aborted=True)
        super().reset()
        self._round += 1
        self._t = 0
        self._finished = False
        self._state = None  # per-env bookkeeping, created on the first pre_step (needs env)
        self._off = None

    # -- per round: offsets ------------------------------------------------------------------------------
    def _begin_round(self, env):
        import numpy as np
        n, dev = env.num_envs, env.device
        rng = np.random.default_rng(_SEED * 1000 + self._round)
        dx = rng.uniform(_DX[0], _DX[1], n)
        dy = rng.uniform(_DY[0], _DY[1], n)
        self._off = np.stack([_BASE[0] + dx, _BASE[1] + dy], axis=1)
        T = lambda x: torch.tensor(x, device=dev, dtype=torch.float32)
        _tb._GRASP_XY_OFFSET_PER_OBJECT["green_block"] = (T(self._off[:, 0]), T(self._off[:, 1]))
        self._status = ["running"] * n  # running | miss | grasped | skipped | timeout
        self._armed = [False] * n
        self._closing = {}  # env -> (t0, z at start, max rise, green pos at start, green quat at start)
        self._init = {}  # env -> (green pos, green quat) at the first step
        self._info = {}  # env -> dict for the log
        org = env.scene.env_origins
        for e in range(n):
            g = env.scene["green_block"].data
            self._init[e] = ((g.root_pos_w[e] - org[e]).cpu().numpy(), g.root_quat_w[e].cpu().numpy())
        print(f"[miss] round {self._round}: green offset (dx, dy) cm per env "
              f"{[[round(100 * float(a), 2), round(100 * float(b), 2)] for a, b in self._off]}", flush=True)

    @staticmethod
    def _yaw(q):
        import numpy as np
        return float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))

    def _motion(self, p0, q0, p1, q1):
        import numpy as np
        d = float(np.linalg.norm(np.asarray(p1)[:2] - np.asarray(p0)[:2])) * 100
        a = (self._yaw(q1) - self._yaw(q0) + math.pi) % (2 * math.pi) - math.pi
        return round(d, 2), round(abs(math.degrees(a)), 1)

    # -- detection (read-only, before each step) -----------------------------------------------------------
    def pre_step(self, env):
        import numpy as np
        from isaaclab.utils.math import quat_apply_inverse
        self._env = env
        if self._off is None:
            self._begin_round(env)
        t = self._t / 60.0
        self._t += 1
        n = env.num_envs
        org = env.scene.env_origins
        robot, box = env.scene["robot"], env.scene["storage_box"].data
        hand_i = robot.body_names.index("panda_hand")
        hand_w = robot.data.body_pos_w[:, hand_i]
        blocks_w = torch.stack([env.scene[b].data.root_pos_w for b in _BLOCKS], dim=1)
        hand_box = quat_apply_inverse(box.root_quat_w, hand_w - box.root_pos_w)
        blocks_box = quat_apply_inverse(box.root_quat_w.unsqueeze(1).expand(n, 3, 4).reshape(-1, 4),
                                        (blocks_w - box.root_pos_w.unsqueeze(1)).reshape(-1, 3)).reshape(n, 3, 3)
        fing = robot.data.joint_pos[:, -2:].sum(dim=1).cpu().numpy()
        blk = (blocks_w - org.unsqueeze(1)).cpu().numpy()
        hbox, bbox = hand_box.cpu().numpy(), blocks_box.cpu().numpy()
        rng = [(-0.1425, 0.1332), (-0.0959, 0.0932), (0.0, 0.11)]
        in_box = np.all((bbox > np.array([[r[0] for r in rng]])) & (bbox < np.array([[r[1] for r in rng]])), axis=2)
        for e in range(n):
            if self._status[e] != "running":
                continue
            fsum = float(fing[e])
            above_box = abs(hbox[e, 0]) < _BOX_HALF_X and abs(hbox[e, 1]) < _BOX_HALF_Y
            if fsum > _OPEN:
                self._armed[e] = True
                self._closing.pop(e, None)
            elif e in self._closing:
                t0, z0, rise, p0, q0 = self._closing[e]
                rise = max(rise, float((blk[e, :, 2] - z0).max()))
                self._closing[e] = (t0, z0, rise, p0, q0)
                if t - t0 >= _CLOSE_WAIT:
                    del self._closing[e]
                    if fsum < _CLOSED and rise <= _RISE_MAX:
                        if blk[e, :, 2].min() < _FALLEN_Z or bool(in_box[e].any()):
                            self._status[e] = "skipped"
                        else:
                            self._save(env, e, t, t0, in_box[e], p0, q0)
                            self._status[e] = "miss"
                    else:
                        self._status[e] = "grasped"
                        g = env.scene["green_block"].data
                        self._info[e] = dict(zip(("shift_cm", "turn_deg"), self._motion(
                            self._init[e][0], self._init[e][1], (g.root_pos_w[e] - org[e]).cpu().numpy(), g.root_quat_w[e].cpu().numpy())))
            elif self._armed[e] and fsum <= _CLOSING_START and not above_box:
                g = env.scene["green_block"].data
                self._closing[e] = (t, blk[e, :, 2].copy(), 0.0, (g.root_pos_w[e] - org[e]).cpu().numpy(), g.root_quat_w[e].cpu().numpy())
                self._armed[e] = False
        if all(s != "running" for s in self._status) or t >= _TIMEOUT:
            self._finish_round(env, t)

    def _save(self, env, e, t, t0, in_box, p0, q0):
        import numpy as np
        from PIL import Image
        org = env.scene.env_origins
        robot, box = env.scene["robot"], env.scene["storage_box"].data
        hand_i = robot.body_names.index("panda_hand")
        o = org[e]
        data = [env.scene[b].data for b in _BLOCKS]
        g = data[0]
        gp, gq = (g.root_pos_w[e] - o).cpu().numpy(), g.root_quat_w[e].cpu().numpy()
        s_cm, t_deg = self._motion(p0, q0, gp, gq)
        s0_cm, t0_deg = self._motion(self._init[e][0], self._init[e][1], gp, gq)
        episode = self._round * env.num_envs + e
        snap = {
            "id": self._n_snap, "trigger": "miss", "t": round(t, 4), "seed": _SEED, "env": e, "episode": episode,
            "joint_pos": robot.data.joint_pos[e].tolist(), "joint_vel": robot.data.joint_vel[e].tolist(),
            "hand_pos": (robot.data.body_pos_w[e, hand_i] - o).tolist(),
            "hand_quat_wxyz": robot.data.body_quat_w[e, hand_i].tolist(),
            "blocks": {b: {"pos": (d.root_pos_w[e] - o).tolist(), "quat_wxyz": d.root_quat_w[e].tolist()} for b, d in zip(_BLOCKS, data)},
            "box": {"pos": (box.root_pos_w[e] - o).tolist(), "quat_wxyz": box.root_quat_w[e].tolist()},
            "in_box": {b: bool(v) for b, v in zip(_BLOCKS, in_box)},
            "video": None, "closing_started_t": round(t0, 4), "nth_of_type": 1,
            "synthetic": True, "round": self._round, "miss_dx": float(self._off[e, 0]), "miss_dy": float(self._off[e, 1]),
            "green_shift_cm": s_cm, "green_turn_deg": t_deg, "green_shift0_cm": s0_cm, "green_turn0_deg": t0_deg,
        }
        img = np.concatenate([env.scene[k].data.output["rgb"][e, :, :, :3].cpu().numpy().astype(np.uint8) for k in ("front", "wrist")], axis=1)
        Image.fromarray(img).resize((img.shape[1] // 2, img.shape[0] // 2)).save(_OUT / f"snap_{self._n_snap:03d}.png")
        with (_OUT / "snapshots.jsonl").open("a") as f:
            f.write(_cj.dumps(snap) + "\n")
        self._info[e] = {"shift_cm": s0_cm, "turn_deg": t0_deg, "snap": self._n_snap}
        print(f"[miss] snapshot {self._n_snap}: env {e} episode {episode} t={t:.1f}s offset cm "
              f"({100 * self._off[e, 0]:.2f}, {100 * self._off[e, 1]:.2f}) green moved {s_cm} cm turned {t_deg} deg (since closing)", flush=True)
        self._n_snap += 1

    def _finish_round(self, env, t, aborted=False):
        self._finished = True
        n = env.num_envs
        for e in range(n):
            if self._status[e] == "running":
                self._status[e] = "timeout"
            info = self._info.get(e, {})
            print("MISS_SEEDLOG " + _cj.dumps({"seed": _SEED, "round": self._round, "env": e, "episode": self._round * n + e,
                  "dx_cm": round(100 * float(self._off[e, 0]), 3), "dy_cm": round(100 * float(self._off[e, 1]), 3),
                  "outcome": self._status[e], **info}), flush=True)
        c = {k: self._status.count(k) for k in ("miss", "grasped", "timeout", "skipped")}
        row = {"round": self._round, "seed": _SEED, "envs": n, **c, "t": round(t, 2), "aborted": aborted,
               "dx_range_cm": [round(100 * float(self._off[:, 0].min()), 2), round(100 * float(self._off[:, 0].max()), 2)],
               "dy_range_cm": [round(100 * float(self._off[:, 1].min()), 2), round(100 * float(self._off[:, 1].max()), 2)]}
        print("MISS_SUMMARY " + _cj.dumps(row), flush=True)
        with (_OUT / "rounds.jsonl").open("a") as f:
            f.write(_cj.dumps({**row, "outcomes": self._status, "dy_cm": [round(100 * float(v), 3) for v in self._off[:, 1]],
                               "dx_cm": [round(100 * float(v), 3) for v in self._off[:, 0]]}) + "\n")
        self._episode_done = True

    # nothing to record: success is never reached, the round just ends in _finish_round
    def success_mask(self, env):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


TASK_REGISTRY["HCIS-ToyBlocksCollection-SingleArm-v0"] = (_MissStateMachine, "keyboard")

'''
_src = _SRC.read_text()
_a = "class RateLimiter:\n"
assert _src.count(_a) == 1, "generate.py changed"
exec(compile(_src.replace(_a, _HOOK + _a), str(_SRC), "exec"))
