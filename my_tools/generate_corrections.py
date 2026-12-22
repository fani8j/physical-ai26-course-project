"""Record correction demonstrations: scripts/datagen/generate.py, but every episode starts from a snapshot of a
real policy failure (made by my_tools/capture_failures.py) and the scripted expert finishes the task from there.

Same flags as generate.py. Environment variables:
  CORR_SNAPSHOTS  comma list of snapshots.jsonl files (or folders that contain one)   [required]
  CORR_SPREAD     rounds group snapshots whose path to the first hover pose differs by at most this factor (1.5)
                  or by at most 7 cm
  CORR_ONLY       "miss" or "freeze" to use only one trigger type (default: both)
  CORR_MAX_ROUNDS stop planning after this many rounds (default: all)
  CORR_MIN_GAP    cm (default 7.0): a start whose next block is closer than this to another block on the table is "crowded"
  CORR_CROWDED    "skip" (default: crowded starts are left out), "separate" (only the crowded ones, in rounds of their own) or "keep" (no filter)
  CORR_SIDS       comma list of snapshot ids ("folder:id") to use (default: all snapshots)
  CORR_DEBUG      folder: also save a 15 fps front|wrist video of every env of every round, named
                  r<round>_e<env>_<trigger>_<ok|fail|fell>.mp4 (failed envs are not recorded in the dataset)
A round is a set of at most --num_envs snapshots with the same blocks in the box and the same trigger type, so the
state machine can run all envs in lockstep. The plan is printed at the start ("[corr] plan: ..."). Use
--num_demos = num_envs * number of planned rounds; extra rounds end at once and record nothing.

Start state: blocks, box and arm are written exactly as in the snapshot (zero velocities), the sim settles for 40
steps, and an env is rejected (never recorded) when a block moved more than 1 cm or the hand is more than 1 cm from
the snapshot. Light and task wording come from the normal reset. The start is set before the first recorded frame.

Correction (then the normal phases finish the task; only successful envs are saved, a fallen block fails only its env):
  miss    the gripper stays CLOSED during the lift and the travel, and opens only at the hover pose above the next
          block (15 steps), then the normal approach, grasp, lift, ... follow.
  freeze  the gripper is already open: the hand goes directly to the hover pose above the next block (it rises first
          only when it is lower than the hover height), then the normal approach follows.
The first travel takes a time proportional to the path length (15 cm/s, at least 20 steps); every env interpolates
along its own path and all arrive together, so the plan groups similar lengths. Later phases of the state machine end
as soon as the hand has arrived (position and orientation within a tolerance, at least a few steps, never longer than
the normal duration), so no phase waits longer than a few frames; the grasp phase (30 steps, gripper closing) and the
last release (30 steps, block settles into the box) keep their normal length, and the approach keeps a short settle.

Per saved episode, datasets/<repo_id>/meta/corrections_source.jsonl gets a line with the snapshot it came from, the
restore errors and the dataset episode index (rows of rejected/failed envs have success false and no episode).
"""
import json as _cj
import math as _cm
import os as _ro
import sys as _cs
from pathlib import Path as _RP

import numpy as _cn

_SRC = _RP(__file__).resolve().parent.parent / "scripts" / "datagen" / "generate.py"
_HOVER, _SPEED = 0.3, 0.0025  # hover height above a block (m, = _HOVER_Z_OFFSET); first travel speed (m/step = 15 cm/s)
_LETTERS = ("green_block", "blue_block", "red_block")


def _argv_int(name, default):
    for i, a in enumerate(_cs.argv):
        if a == name and i + 1 < len(_cs.argv):
            return int(_cs.argv[i + 1])
        if a.startswith(name + "="):
            return int(a.split("=", 1)[1])
    return default


def load_snapshots(spec):
    """Read snapshots.jsonl files; every snapshot gets a 'sid' (folder name:id) for the source log."""
    snaps = []
    for part in [p for p in spec.split(",") if p.strip()]:
        p = _RP(part.strip())
        p = p / "snapshots.jsonl" if p.is_dir() else p
        for line in p.read_text().splitlines():
            s = _cj.loads(line)
            s["sid"] = f"{p.parent.name}:{s['id']}"
            snaps.append(s)
    return snaps


def path_length(s):
    """(rise, total path) from the snapshot's hand to the hover pose above the next block, in metres."""
    inb = {b for b in _LETTERS if s["in_box"][b]}
    nxt = next(b for b in _LETTERS if b not in inb)
    goal = _cn.array(s["blocks"][nxt]["pos"]) + [0, 0, _HOVER]
    hand = _cn.array(s["hand_pos"])
    rise = goal[2] - hand[2] if goal[2] - hand[2] > 0.02 else 0.0
    w1 = hand + [0, 0, rise]
    return rise, rise + float(_cn.linalg.norm(goal - w1))


def block_gap(s):
    """Distance (m, xy) from the next block to the nearest other block that is still on the table; None when it is the only one."""
    free = [b for b in _LETTERS if not s["in_box"][b]]
    p = {b: _cn.array(s["blocks"][b]["pos"][:2]) for b in free}
    others = [float(_cn.linalg.norm(p[free[0]] - p[b])) for b in free[1:]]
    return min(others) if others else None


def build_plan(snaps, n_envs, spread=1.5, only=None, max_rounds=None, min_gap=0.0, crowded="skip"):
    """Group snapshots into rounds: same blocks in the box, same trigger, path lengths within a factor `spread`.
    Starts where the next block is closer than `min_gap` to another block on the table (the real policy pushes blocks together and the
    expert's grasp then often fails: 4.7-6 cm in the earlier tests) are handled by `crowded`: "skip" (left out), "separate" (only those, in
    rounds of their own) or "keep" (no filter)."""
    groups = {}
    n_crowded = 0
    for s in snaps:
        inb = tuple(i for i, b in enumerate(_LETTERS) if s["in_box"][b])
        if len(inb) == 3 or (only and s["trigger"] != only):
            continue
        g = block_gap(s)
        is_crowded = min_gap > 0 and g is not None and g < min_gap
        n_crowded += is_crowded
        if (crowded == "skip" and is_crowded) or (crowded == "separate" and not is_crowded):
            continue
        groups.setdefault((inb, s["trigger"]), []).append((path_length(s)[1], s))
    rounds = []
    for (inb, trig), items in groups.items():
        items.sort(key=lambda x: x[0])
        i = 0
        while i < len(items):
            j = i + 1
            # similar = within a factor `spread` or within 7 cm of the shortest path of the round
            while j < len(items) and j - i < n_envs and items[j][0] <= max(items[i][0] * spread, items[i][0] + 0.07):
                j += 1
            rounds.append({"in_box": list(inb), "trigger": trig, "snaps": [s for _, s in items[i:j]],
                           "L": [round(float(L), 3) for L, _ in items[i:j]]})
            i = j
    rounds.sort(key=lambda r: -len(r["snaps"]))
    print(f"[corr] gap filter: min_gap {100 * min_gap:.1f} cm, mode {crowded}: {n_crowded} crowded starts of {len(snaps)} snapshots", flush=True)
    return rounds[:max_rounds] if max_rounds else rounds


_CORR_PLAN = []
if _ro.environ.get("CORR_SNAPSHOTS"):
    _ALL = load_snapshots(_ro.environ["CORR_SNAPSHOTS"])
    if _ro.environ.get("CORR_SIDS"):
        _ALL = [x for x in _ALL if x["sid"] in _ro.environ["CORR_SIDS"].split(",")]
    _CORR_PLAN = build_plan(_ALL, _argv_int("--num_envs", 1),
                            float(_ro.environ.get("CORR_SPREAD", "1.5")), _ro.environ.get("CORR_ONLY") or None,
                            int(_ro.environ["CORR_MAX_ROUNDS"]) if _ro.environ.get("CORR_MAX_ROUNDS") else None,
                            float(_ro.environ.get("CORR_MIN_GAP", "7.0")) / 100, _ro.environ.get("CORR_CROWDED", "skip"))
    print(f"[corr] plan: {len(_CORR_PLAN)} rounds, snapshots per round {[len(r['snaps']) for r in _CORR_PLAN]}, "
          f"trigger {[r['trigger'] for r in _CORR_PLAN]}, in box {[r['in_box'] for r in _CORR_PLAN]}, "
          f"path m {[r['L'] for r in _CORR_PLAN]}", flush=True)

_HOOK = '''
import math
import simulator.datagen.state_machine.toy_blocks_collection as _tb


class _CorrectionStateMachine(ToyBlocksCollectionStateMachine):
    _HOLD, _OPEN_HOLD, _ARRIVE_WAIT = 5, 15, 25  # steps: hold the start (recorder skips 5), open at hover, wait for arrival
    # phase -> (position tolerance m, rotation tolerance rad, minimum steps, extra settle steps after arrival)
    _ARRIVE = {0: (0.012, 0.05, 20, 0), 1: (0.004, 0.03, 45, 8), 4: (0.015, 0.08, 20, 0), 5: (0.012, 0.08, 15, 0)}
    _RESTORE_TOL = 0.01  # m
    # transit phases also end when the hand has been (nearly) at rest for _STALL steps while within _STALL_ERR of the target: the
    # arm sometimes converges to a point that misses the tolerances and would wait out the whole fixed duration
    _STALL_PHASES, _STALL, _STALL_MOVE, _STALL_ERR = (0, 4, 5), 8, 0.0006, 0.06  # steps, m per step, m

    def __init__(self):
        super().__init__()
        self._round, self._pending, self._stage, self._k = -1, False, 3, 0
        self._snaps, self._skip, self._valid, self._lost = [], set(), None, None
        self._tgt = self._tq = self._env = None
        self._rest = []

    def reset(self):
        super().reset()
        self._round += 1
        self._events_dt = list(_tb._PHASE_DURATIONS_PER_OBJECT) * len(_tb._OBJECT_NAMES)
        self._valid = self._lost = None
        self._log_done, self._phase_log, self._arr_k = False, [], None
        self._dbg_w, self._dbg_n = {}, 0
        self._prev_ee, self._rest_k = None, 0
        if self._round >= len(_CORR_PLAN):
            self._snaps, self._pending, self._episode_done = [], False, True
            print(f"[corr] round {self._round}: plan used up, nothing to record", flush=True)
            return
        rnd = _CORR_PLAN[self._round]
        self._snaps, self._kind, self._skip = rnd["snaps"], rnd["trigger"], set(rnd["in_box"])
        self._current_object_idx = min(set(range(3)) - self._skip)
        self._event = self._current_object_idx * _tb._PHASES_PER_OBJECT + 1  # phase 0 is replaced by the stages below
        self._pending, self._stage, self._k = True, 0, 0
        print(f"[corr] round {self._round}: {len(self._snaps)} snapshots {[s['sid'] for s in self._snaps]}, "
              f"trigger {self._kind}, in box {sorted(self._skip)}", flush=True)

    # -- start state ---------------------------------------------------------------------------------------
    def _settle(self, env, steps):
        for _ in range(steps):
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)

    def _apply_start(self, env):
        n, dev = env.num_envs, env.device
        org, robot = env.scene.env_origins, env.scene["robot"]
        names = list(_tb._OBJECT_NAMES) + [_tb._STORAGE_BOX_NAME]
        T = lambda x: torch.tensor(x, device=dev, dtype=torch.float32)
        q = robot.data.joint_pos.clone()
        pose = {nm: env.scene[nm].data.root_state_w[:, :7].clone() for nm in names}
        want = {nm: pose[nm][:, :3].clone() for nm in names}
        hand_want = robot.data.body_pos_w[:, self._ee_body_idx].clone()
        valid = torch.zeros(n, dtype=torch.bool, device=dev)
        for e, s in enumerate(self._snaps[:n]):
            valid[e] = True
            q[e] = T(s["joint_pos"])
            for nm in names:
                d = s["box"] if nm == _tb._STORAGE_BOX_NAME else s["blocks"][nm]
                pose[nm][e, :3] = org[e] + T(d["pos"])
                pose[nm][e, 3:7] = T(d["quat_wxyz"])
                want[nm][e] = pose[nm][e, :3]
            hand_want[e] = org[e] + T(s["hand_pos"])
        zero6 = torch.zeros(n, 6, device=dev)
        for nm in names:
            env.scene[nm].write_root_pose_to_sim(pose[nm])
            env.scene[nm].write_root_velocity_to_sim(zero6)
        robot.write_joint_state_to_sim(position=q, velocity=torch.zeros_like(q))
        robot.set_joint_position_target(q)
        self._settle(env, 40)
        e_hand = (self._ee_pos_w(robot) - hand_want).norm(dim=-1)
        e_blk = torch.stack([(env.scene[nm].data.root_pos_w - want[nm]).norm(dim=-1) for nm in names[:3]]).max(0).values
        bad = valid & ((e_hand > self._RESTORE_TOL) | (e_blk > self._RESTORE_TOL))
        self._restore_cm = (100 * e_hand).tolist(), (100 * e_blk).tolist()
        self._valid, self._lost = valid & ~bad, torch.zeros(n, dtype=torch.bool, device=dev)
        self._rest = [env.scene[nm].data.root_state_w.clone() for nm in names[:3]]
        print(f"[corr] restore error cm hand {[round(x, 2) for x in self._restore_cm[0][:len(self._snaps)]]} "
              f"block {[round(x, 2) for x in self._restore_cm[1][:len(self._snaps)]]}; rejected {bad.nonzero().squeeze(-1).tolist()}",
              flush=True)
        # first travel: start -> (rise to hover height, only when lower) -> hover pose above the next block
        nm = _tb._OBJECT_NAMES[self._current_object_idx]
        goal = env.scene[nm].data.root_pos_w.clone()
        goal[:, 2] += _tb._HOVER_Z_OFFSET
        self._start = self._ee_pos_w(robot).clone()
        self._start_quat = self._ee_quat_w(robot).clone()
        rise = goal[:, 2] - self._start[:, 2]
        self._rise = torch.where(rise > 0.02, rise, torch.zeros_like(rise))
        self._w1 = self._start.clone()
        self._w1[:, 2] += self._rise
        length = self._rise + (goal - self._w1).norm(dim=-1)
        self._steps = int(min(max(math.ceil(float(length[self._valid].max()) / 0.0025) if self._valid.any() else 20, 20), 300))
        self._base = None
        try:
            self._base = int(env.recorder_manager._dataset_file_handler.get_num_episodes())
        except Exception:
            pass
        print(f"[corr] first path cm {[round(100 * x, 1) for x in length.tolist()[:len(self._snaps)]]} -> {self._steps} steps, "
              f"kind {self._kind}", flush=True)

    # -- state machine -------------------------------------------------------------------------------------
    def pre_step(self, env):
        self._env = env
        if self._pending:
            self._apply_start(env)
            self._pending = False
        # generate.py aborts the round for every env when any block is below z = 0: park it and fail only this env
        for nm, r0 in zip(_tb._OBJECT_NAMES, self._rest):
            low = env.scene[nm].data.root_pos_w[:, 2] < 0.2
            if low.any():
                ids = low.nonzero().squeeze(-1)
                env.scene[nm].write_root_state_to_sim(r0[ids], env_ids=ids)
                print(f"[corr] {nm} fell in envs {ids.tolist()}", flush=True)
                self._lost |= low
        if self._DBG is not None and self._valid is not None:
            self._dbg_frame(env)

    # optional debug video of every env of a round (CORR_DEBUG=<folder>), 15 fps, front | wrist; read-only
    _DBG = _RP(_ro.environ["CORR_DEBUG"]) if _ro.environ.get("CORR_DEBUG") else None

    def _dbg_frame(self, env):
        import av
        import numpy as np

        self._dbg_n += 1
        if self._dbg_n % 4:
            return
        img = [env.scene[k].data.output["rgb"][:, ::2, ::2, :3].cpu().numpy().astype(np.uint8) for k in ("front", "wrist")]
        for e in range(len(self._snaps)):
            if e not in self._dbg_w:
                self._DBG.mkdir(parents=True, exist_ok=True)
                c = av.open(str(self._DBG / f"r{self._round}_e{e}.tmp.mp4"), "w")
                s = c.add_stream("libx264", rate=15)
                s.width, s.height, s.pix_fmt, s.options = 640, 240, "yuv420p", {"crf": "26", "preset": "veryfast"}
                self._dbg_w[e] = (c, s)
            c, s = self._dbg_w[e]
            c.mux(s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(np.concatenate([img[0][e], img[1][e]], axis=1)), format="rgb24")))

    def success_mask(self, env):
        ok = super().success_mask(env)
        if self._valid is None:
            return torch.zeros_like(ok)
        mask = ok & self._valid & ~self._lost
        if not self._log_done:
            self._log_done = True
            self._write_source_log(mask)
        return mask

    def _write_source_log(self, mask):
        ok = mask.tolist()
        rank = 0
        rows = []
        for e, s in enumerate(self._snaps):
            row = {"round": self._round, "env": e, "snapshot": s["sid"], "trigger": self._kind, "valid": bool(self._valid[e]),
                   "restore_hand_cm": round(self._restore_cm[0][e], 3), "restore_block_cm": round(self._restore_cm[1][e], 3),
                   "fell": bool(self._lost[e]), "success": bool(ok[e]), "dataset_episode": None}
            rows.append(row)
        for e in range(len(ok)):  # the recorder saves the successful envs of a round in env order
            if ok[e]:
                if e < len(rows) and self._base is not None:
                    rows[e]["dataset_episode"] = self._base + rank
                rank += 1
        repo = getattr(args_cli, "lerobot_dataset_repo_id", None)
        path = _RP("datasets") / repo / "meta" if (args_cli.record and repo) else _RP("logs_r5")
        path.mkdir(parents=True, exist_ok=True)
        with (path / "corrections_source.jsonl").open("a") as f:
            for r in rows:
                f.write(_cj.dumps(r) + "\\n")
        for e, (c, s) in self._dbg_w.items():
            c.mux(s.encode())
            c.close()
            tag = "ok" if ok[e] else "fell" if bool(self._lost[e]) else "fail"
            (self._DBG / f"r{self._round}_e{e}.tmp.mp4").rename(self._DBG / f"r{self._round}_e{e}_{self._kind}_{tag}.mp4")
        self._dbg_w = {}
        print(f"[corr] round {self._round} phases (object, phase, steps): {self._phase_log}", flush=True)

    def _joint_position_franka_action(self, env, target_pos_w, target_quat_w, gripper_cmd):
        self._tgt, self._tq = target_pos_w.clone(), target_quat_w.clone()
        return super()._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)

    def get_action(self, env):
        self._env = env
        if self._stage > 2:
            return super().get_action(env)
        robot, n, dev = env.scene["robot"], env.num_envs, env.device
        robot.write_joint_damping_to_sim(damping=10.0)
        name = _tb._OBJECT_NAMES[self._current_object_idx]
        obj = env.scene[name].data
        goal = obj.root_pos_w.clone()
        goal[:, 2] += _tb._HOVER_Z_OFFSET
        quat = self._gripper_down_quat_w(obj.root_quat_w.clone(), n, dev, obj.root_quat_w.dtype,
                                         yaw_offset=_tb._GRASP_YAW_OFFSET_PER_OBJECT.get(name, 0.0))
        closed = self._kind == "miss" and self._stage < 2
        if self._stage == 0:
            pos, quat = self._start, self._start_quat
        elif self._stage == 1:
            s = min(self._k / self._steps, 1.0)
            l1 = self._rise
            l2 = (goal - self._w1).norm(dim=-1)
            d = s * (l1 + l2)
            f1 = (d / l1.clamp_min(1e-6)).clamp(max=1.0).unsqueeze(-1)
            f2 = ((d - l1) / l2.clamp_min(1e-6)).clamp(0.0, 1.0).unsqueeze(-1)
            pos = torch.where((d < l1).unsqueeze(-1), self._start + (self._w1 - self._start) * f1, self._w1 + (goal - self._w1) * f2)
        else:
            pos = goal
        grip = _tb._GRIPPER_CLOSE if closed else _tb._GRIPPER_OPEN
        return self._joint_position_franka_action(env, pos, quat, _tb._constant_gripper(n, dev, grip))

    def _arrived(self, tol, rtol):
        robot = self._env.scene["robot"]
        v = self._valid & ~self._lost
        if not bool(v.any()):
            return True
        perr = (self._tgt - self._ee_pos_w(robot)).norm(dim=-1)
        rot = _tb.axis_angle_from_quat(_tb._shortest_quat(_tb.quat_mul(self._tq, _tb.quat_inv(self._ee_quat_w(robot))))).norm(dim=-1)
        return bool((perr[v] < tol).all() and (rot[v] < rtol).all())

    def advance(self):
        if self._episode_done:
            return
        if self._stage <= 2:
            self._k += 1
            if self._stage == 0 and self._k >= self._HOLD:
                self._stage, self._k = 1, 0
            elif self._stage == 1 and self._k >= self._steps:
                if self._arrived(0.012, 0.05) or self._k >= self._steps + self._ARRIVE_WAIT:
                    self._phase_log.append(("first travel", self._k))
                    self._stage, self._k = (2 if self._kind == "miss" else 3), 0
            elif self._stage == 2 and self._k >= self._OPEN_HOLD:
                self._stage, self._k = 3, 0
            if self._stage == 3:
                self._step_count = 0
            return
        ph = self._event % _tb._PHASES_PER_OBJECT
        robot = self._env.scene["robot"]
        v = self._valid & ~self._lost
        ee = self._ee_pos_w(robot).clone()
        if self._prev_ee is not None and bool(v.any()):
            self._rest_k = self._rest_k + 1 if bool((ee - self._prev_ee)[v].norm(dim=-1).max() < self._STALL_MOVE) else 0
        self._prev_ee = ee
        if ph in self._STALL_PHASES and self._rest_k >= self._STALL and self._step_count + 1 >= 20 \
                and bool(((self._tgt - ee).norm(dim=-1)[v] < self._STALL_ERR).all() if bool(v.any()) else True):
            self._events_dt[self._event] = self._step_count + 1
        if ph in self._ARRIVE:
            tol, rtol, mn, extra = self._ARRIVE[ph]
            if self._step_count + 1 >= mn and self._arrived(tol, rtol):
                if self._arr_k is None:
                    self._arr_k = self._step_count
                if self._step_count - self._arr_k >= extra:
                    self._events_dt[self._event] = self._step_count + 1
        prev, steps = self._event, self._step_count + 1
        super().advance()
        if self._step_count == 0:
            self._phase_log.append((prev // _tb._PHASES_PER_OBJECT, prev % _tb._PHASES_PER_OBJECT, steps))
            self._arr_k, self._rest_k = None, 0
        while not self._episode_done and self._current_object_idx in self._skip:
            self._event += _tb._PHASES_PER_OBJECT
            self._current_object_idx += 1
            if self._event >= len(self._events_dt):
                self._episode_done = True


TASK_REGISTRY["HCIS-ToyBlocksCollection-SingleArm-v0"] = (_CorrectionStateMachine, "keyboard")

'''
_src = _SRC.read_text()
_a = "class RateLimiter:\n"
assert _src.count(_a) == 1, "generate.py changed"
exec(compile(_src.replace(_a, _HOOK + _a), str(_SRC), "exec"))
