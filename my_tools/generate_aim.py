"""Record "aim correction" clips: scripts/datagen/generate.py (unmodified) with a state machine whose episodes are SHORT CLIPS.

A clip starts with an OPEN gripper, off-centre above the next block, shifts sideways while descending, grasps, lifts and ends:
the model sees "hand off-centre, block in the wrist view -> move sideways while going down", which the normal demos (always centred
before the descent) never show, and no upward motion before the grasp (an up/down conflict caused freezes before).

Same flags as generate.py. Environment variables:
  AIM_PLAN   comma list of round scenarios, used in order and repeated (default 20 rounds = 65% G, 35% R; B is left out because the policy
             hardly ever misses blue and the blue clips were unreliable):
               G  green is next, the box is empty          R  red is next, green and blue are in the box
               B  blue is next, green is in the box
             All envs of a round share the scenario (the state machine runs them in lockstep) and the same start height (+-1.5 cm).
  AIM_OFFSET_RANGE "min,max" cm (default 1.0,7.0)   AIM_OFFSET_SPLIT "split,share" (default 4.5,0.7: 70% of the offsets below 4.5 cm)
  AIM_DIRS "a,b,c" shares of the offset directions around -y, around +y, uniform (default 0.5,0.25,0.25)
  AIM_HIGH_MIN cm (default 12): minimum start height of offsets above the split
             (the earlier version: AIM_OFFSET_RANGE=1.0,4.5 AIM_OFFSET_SPLIT=4.5,1.0 AIM_DIRS=0.3,0.3,0.4)
  AIM_LEAD steps (default 14; 24 made the wait at the table longer): the commanded path runs this far ahead, the arm lags it by about 0.3 s
  AIM_GATE_MM mm (default 3.2): the descent is held above the fingertip clearance height while the sideways error is larger
  AIM_YAW_ERR rad (default 0.15): start yaw error of the hand, uniform +-      AIM_BLOCK_TURN rad (default 0.4): random turn of the target block, uniform +-
  AIM_DEBUG  folder: also save a 15 fps front|wrist video of every env of every round (failed envs are not recorded in the dataset).
Use --num_demos = num_envs * number of rounds. The recorder keeps only the envs that succeeded; a fallen block, a failed IK start or a
block that is not held at the end only fails its own env.

Start pose: the state machine's own grasp anchor (retreat and per-object offsets included; the offset is relative to this anchor, not to the
block centre) + a horizontal offset of 1.0-7.0 cm (70% of the clips below 4.5 cm; directions: 50% within +-35 deg of -y, 25% around +y,
25% uniform; parameters AIM_OFFSET_RANGE, AIM_OFFSET_SPLIT, AIM_DIRS, AIM_HIGH_MIN, see below) at 8-24 cm above the approach
height (end z of the path, see below), yaw error U(+-0.15 rad). The height of a round is uniform in 8-24 cm; a start is lifted only when the
planner needs more descent (see "h_raised" in the log). In-box blocks are dropped into the box, the target block gets a small
turn (+-0.4 rad) and nudge (+-1 cm), as in generate_recovery_v2.py.

Path (one smooth motion, cubic ease, no stop, all envs of a round use the same duration):
  height  z(t) = end z + h * (1 - s(t)),  s = cubic smoothstep over T; end z = table top (0.364 m) + fingertip offset (measured, 11.2 cm) + 3 mm,
          the lowest hand height the arm can reach: the state machine's own approach target (anchor z + 2 cm) lies below it, its grasp presses on the table
  aim     offset(t) = offset * (1 - s(t / t_c)),  yaw error likewise; t_c = the time at which the hand is MARGIN (1.5 cm) above the
          height where the fingertips touch (block top + 1 cm); T grows until the peak speeds stay <= 20 cm/s (down) and 15 cm/s (sideways).
  so the horizontal error is gone before the fingertips reach the top of the block (+1 cm); low starts shift while descending slowly
  and never touch the block from the side.
Then the normal state-machine phases: grasp (30 steps, gripper closing), lift (100 steps) and the first 30 steps of the move above
the box (about 0.5 s), then the clip ends. Fingertip height = hand height + (finger link z offset) - 5.5 cm, measured in the sim;
the block top comes from the block's mesh vertices (read from the live USD stage before the first reset) and its current pose.
A clip is saved when the block was lifted > 5 cm and is still raised > 5 cm within 12 cm of the hand with the fingers apart at the end.
Per env, datasets/<repo_id>/meta/aim_source.jsonl gets: scenario, offset xy, height, yaw error, block position, success and checks.
"""
import json as _aj
import math as _am
import os as _ro
import sys as _cs
from pathlib import Path as _RP

import numpy as _an

_SRC = _RP(__file__).resolve().parent.parent / "scripts" / "datagen" / "generate.py"
_VZ_MAX, _VH_MAX, _T_MIN, _MARGIN = 0.20, 0.15, 0.7, 0.015  # m/s, m/s, s, m
_TABLE_TOP = 0.364  # m, table surface (toy_blocks_collection_env_cfg.py); 40 good policy grasps closed at hand z >= 0.476 = table top + 0.112 fingertip offset


def _argv_val(name, default):
    for i, a in enumerate(_cs.argv):
        if a == name and i + 1 < len(_cs.argv):
            return int(_cs.argv[i + 1])
        if a.startswith(name + "="):
            return int(a.split("=", 1)[1])
    return default


def smoothstep(x):
    x = _an.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def inv_smoothstep(y):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if smoothstep(mid) < y:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def plan_round(h, r, c, hz=60):
    """h, r, c: (n,) start height above the approach target, horizontal offset and clearance height (hand height above the approach
    target at which the fingertips are 1 cm above the block top), all in metres. Returns T (steps), z_rel (n, T+1) height above the
    approach target and w (n, T+1) remaining fraction of the horizontal offset and yaw error (1 at the start, 0 from t_c on)."""
    h, r, c = (_an.asarray(x, dtype=float) for x in (h, r, c))
    need = c + _MARGIN
    assert (h > need + 0.005).all(), "start too low for the clearance"
    tau_c = _an.array([inv_smoothstep(1.0 - n / x) for n, x in zip(need, h)])
    t_s = max(_T_MIN, 1.5 * h.max() / _VZ_MAX, float((1.5 * r / (_VH_MAX * tau_c)).max()))
    steps = int(_an.ceil(t_s * hz))
    tau = _an.arange(steps + 1) / steps
    return steps, h[:, None] * (1.0 - smoothstep(tau[None, :])), 1.0 - smoothstep(tau[None, :] / tau_c[:, None]), tau_c


def _csv(name, default):
    return [float(x) for x in _ro.environ.get(name, default).split(",")]


# offset distribution (AIM_OFFSET_RANGE = min,max in cm; AIM_OFFSET_SPLIT = split cm, share of the clips with an offset below it;
# AIM_DIRS = shares of the directions: around -y, around +y, uniform; AIM_HIGH_MIN = minimum start height in cm for offsets above the split)
_OFF_MIN, _OFF_MAX = (x / 100 for x in _csv("AIM_OFFSET_RANGE", "1.0,7.0"))
_OFF_SPLIT, _P_INNER = _csv("AIM_OFFSET_SPLIT", "4.5,0.7")
_OFF_SPLIT /= 100
_DIRS = _an.array(_csv("AIM_DIRS", "0.5,0.25,0.25"))
_HIGH_MIN = _csv("AIM_HIGH_MIN", "12")[0] / 100
_YAW_ERR = _csv("AIM_YAW_ERR", "0.15")[0]  # rad, start yaw error of the hand: uniform +-
_BLOCK_TURN = _csv("AIM_BLOCK_TURN", "0.4")[0]  # rad, random turn of the target block about z: uniform +-
_LEAD = int(_csv("AIM_LEAD", "14")[0])  # steps the commanded descent runs ahead of the time axis: the arm lags the command by about 0.3 s
_LEAD_H = int(_csv("AIM_LEAD_H", "30")[0])  # same for the sideways shift and the yaw (these axes lag longer, about 0.6 s)
# hand height (m, env frame) at which the fingers stop on the table / the block, from 40 good policy grasps and the aim tests: the lowest the hand can go
_PRELOAD = 0.015  # m
_GATE_LAT = _csv("AIM_GATE_MM", "3.2")[0] / 1000
_CONTACT_Z = {"green_block": 0.493, "blue_block": 0.476, "red_block": 0.476}


def _allocate(rng, n, shares):
    """n labels 0..k-1 with counts floor(shares*n) plus the remaining labels drawn with probability proportional to the fractional
    parts (so the shares are exact on average and never more than one label off), in random order."""
    shares = _an.asarray(shares, dtype=float) / _an.sum(shares)
    base = _an.floor(shares * n + 1e-9).astype(int)
    frac = shares * n - base
    rest = n - int(base.sum())
    if rest > 0:
        for k in rng.choice(len(shares), size=rest, replace=False, p=frac / frac.sum()):
            base[k] += 1
    return rng.permutation(_an.repeat(_an.arange(len(shares)), base))


def sample_round(rng, n, h_round):
    """Per env: height (m), offset magnitude (m), offset angle (rad, world frame, x axis = 0), yaw error (rad).
    Offsets: share _P_INNER uniform in [min, split], the rest uniform in [split, max]; directions: stratified shares of a +-35 deg cone
    around -y, a cone around +y and uniform; offsets above the split start at >= _HIGH_MIN so that the shift ends before the block top."""
    h = _an.clip(h_round + rng.uniform(-0.015, 0.015, n), 0.08, 0.24)
    inner = _allocate(rng, n, [_P_INNER, 1 - _P_INNER]) == 0
    r = _an.where(inner, rng.uniform(_OFF_MIN, _OFF_SPLIT, n), rng.uniform(_OFF_SPLIT, _OFF_MAX, n))
    h = _an.where(r > _OFF_SPLIT, _an.maximum(h, _HIGH_MIN), h)
    cls = _allocate(rng, n, _DIRS)
    cone = rng.uniform(-_am.radians(35), _am.radians(35), n)
    ang = _an.where(cls == 0, -_am.pi / 2 + cone, _an.where(cls == 1, _am.pi / 2 + cone, rng.uniform(0, 2 * _am.pi, n)))
    return h, r, ang, rng.uniform(-_YAW_ERR, _YAW_ERR, n)


_AIM_PLAN = [p.strip() for p in _ro.environ.get("AIM_PLAN", "G,G,R,G,R,G,G,R,G,R,G,G,R,G,G,R,G,R,G,G").split(",") if p.strip()]  # 13 G + 7 R = 65% / 35%
assert all(p in ("G", "R", "B") for p in _AIM_PLAN), "AIM_PLAN letters: G R B"
_AIM_SEED = _argv_val("--seed", 0)

_HOOK = '''
import math
import simulator.datagen.state_machine.toy_blocks_collection as _tb
from isaaclab.utils.math import matrix_from_quat as _mq


class _AimStateMachine(ToyBlocksCollectionStateMachine):
    _HOLD = 5  # steps the recorder skips: hold the start pose
    _CASE = {"G": ((), 0), "B": ((0,), 1), "R": ((0, 1), 2)}  # blocks already in the box, index of the next block
    _FINGER_LEN = 0.055  # m from the finger link origin to the lowest point of the finger
    _IK_TOL = 0.003  # m, start pose accuracy
    _DBG = _RP(_ro.environ["AIM_DEBUG"]) if _ro.environ.get("AIM_DEBUG") else None

    def __init__(self):
        super().__init__()
        self._round, self._pending, self._stage, self._k = -1, False, 3, 0
        self._skip, self._valid, self._lost, self._verts = set(), None, None, {}
        self._tgt = self._tq = self._env = None
        self._rest = []

    # -- block geometry from the live USD stage (before the first reset, blocks still at their spawn pose) ----
    def setup(self, env):
        try:
            import numpy as np
            import omni.usd
            from pxr import Usd, UsdGeom

            stage = omni.usd.get_context().get_stage()
            for nm in _tb._OBJECT_NAMES:
                path = env.scene[nm].cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace("env_.*", "env_0")
                root = stage.GetPrimAtPath(path)
                xc = UsdGeom.XformCache(Usd.TimeCode.Default())
                m0 = np.array(xc.GetLocalToWorldTransform(root))
                pts = []
                for p in Usd.PrimRange(root):
                    if p.IsA(UsdGeom.Mesh):
                        pw = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=float)
                        mm = np.array(xc.GetLocalToWorldTransform(p))
                        pts.append((np.c_[pw, np.ones(len(pw))] @ mm)[:, :3])
                world = np.vstack(pts)
                sc = np.linalg.norm(m0[:3, :3], axis=1)  # the root prims carry a scale (0.025 for the triangle): keep it, drop only the rotation
                local = (world - m0[3, :3]) @ (m0[:3, :3] / sc[:, None]).T  # metric vertices in the root frame (row-vector convention)
                self._verts[nm] = torch.tensor(local, dtype=torch.float32, device=env.device)
                print(f"[aim] {nm}: {len(local)} vertices, root scale {np.round(sc, 4).tolist()}, root-frame range x {local[:, 0].min():.3f}..{local[:, 0].max():.3f} "
                      f"y {local[:, 1].min():.3f}..{local[:, 1].max():.3f} z {local[:, 2].min():.3f}..{local[:, 2].max():.3f} m", flush=True)
        except Exception as ex:  # no geometry: the planner cannot know the clearance
            print(f"[aim] block geometry unavailable: {ex!r}", flush=True)
            raise
        super().setup(env)

    def reset(self):
        super().reset()
        self._round += 1
        self._events_dt = list(_tb._PHASE_DURATIONS_PER_OBJECT) * len(_tb._OBJECT_NAMES)
        self._letter = _AIM_PLAN[self._round % len(_AIM_PLAN)]
        done, nxt = self._CASE[self._letter]
        self._skip, self._current_object_idx = set(done), nxt
        self._pending, self._stage, self._k = True, 0, 0
        self._valid = self._lost = None
        self._log_done, self._dbg_w, self._dbg_n, self._trace = False, {}, 0, []
        print(f"[aim] round {self._round}: scenario {self._letter} (next {_tb._OBJECT_NAMES[nxt]}, in box {sorted(self._skip)})", flush=True)

    # -- start state ---------------------------------------------------------------------------------------
    def _settle(self, env, steps):
        for _ in range(steps):
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)

    def _set_arm(self, env, pos_w, yaw, finger):
        """Differential IK by teleporting the arm (open fingers); returns the remaining position error per env."""
        robot, n = env.scene["robot"], env.num_envs
        down = _tb.quat_from_euler_xyz(torch.full((n,), math.pi, device=env.device), torch.zeros(n, device=env.device), yaw)
        q = self._rest_joint_pos.clone()
        q[:, 7:] = finger
        inv = _tb.quat_inv(robot.data.root_quat_w)
        for it in range(300):
            robot.write_joint_state_to_sim(position=q, velocity=torch.zeros_like(q))
            robot.set_joint_position_target(q)
            self._settle(env, 1)
            err = pos_w - self._ee_pos_w(robot)
            rot = _tb.axis_angle_from_quat(_tb._shortest_quat(_tb.quat_mul(down, _tb.quat_inv(self._ee_quat_w(robot)))))
            if it == 299 or (float(err.norm(dim=-1).max()) < 0.0008 and float(rot.norm(dim=-1).max()) < 0.01):
                break
            delta = torch.cat([_tb._clamp_delta(_tb.quat_apply(inv, err), 0.05), _tb._clamp_delta(_tb.quat_apply(inv, rot), 0.2)], dim=-1)
            arm = q[:, self._arm_joint_ids] + self._compute_delta_joint_pos(delta, self._ee_jacobian_root(robot))
            q[:, self._arm_joint_ids] = self._clamp_arm_joint_pos(robot, arm)
        return err.norm(dim=-1)

    def _anchor(self, env, name):
        """The state machine's grasp anchor of a block from its live pose (retreat and per-object offsets)."""
        robot = env.scene["robot"]
        a = _tb._retreat_xy_toward(env.scene[name].data.root_pos_w.clone(), robot.data.root_pos_w, _tb._GRASP_RETREAT_PER_OBJECT[name])
        a[:, :2] += torch.tensor(_tb._GRASP_XY_OFFSET_PER_OBJECT[name], device=env.device)
        return a

    def _apply_start(self, env):
        import numpy as np

        n, dev = env.num_envs, env.device
        rng = np.random.default_rng(_AIM_SEED * 1000 + self._round)
        u = lambda lo, hi, *s: torch.tensor(rng.uniform(lo, hi, s if s else n), dtype=torch.float32, device=dev)
        zero = torch.zeros(n, 6, device=dev)
        box = env.scene[_tb._STORAGE_BOX_NAME].data.root_pos_w.clone()
        blocks = [env.scene[b] for b in _tb._OBJECT_NAMES]
        for i, (name, o) in enumerate(zip(_tb._OBJECT_NAMES, blocks)):
            pose = o.data.root_state_w[:, :7].clone()
            if i in self._skip:  # already delivered: drop it where the state machine drops it
                dx, dy = _tb._DROP_XY_OFFSET_PER_OBJECT[name]
                pose[:, 0] = box[:, 0] + dx * 0.6 + u(-0.015, 0.015)
                pose[:, 1] = box[:, 1] + dy * 0.6 + u(-0.015, 0.015)
                pose[:, 2] = box[:, 2] + 0.07
            elif i == self._current_object_idx:  # a small nudge and turn of the target block
                pose[:, :2] += u(-0.01, 0.01, n, 2)
                turn = _tb.quat_from_euler_xyz(torch.zeros(n, device=dev), torch.zeros(n, device=dev), u(-_BLOCK_TURN, _BLOCK_TURN))
                pose[:, 3:7] = _tb.quat_mul(turn, pose[:, 3:7])
            o.write_root_pose_to_sim(pose)
            o.write_root_velocity_to_sim(zero)
        self._settle(env, 60)
        self._rest = [o.data.root_state_w.clone() for o in blocks]
        box_rest = env.scene[_tb._STORAGE_BOX_NAME].data.root_state_w.clone()

        name = _tb._OBJECT_NAMES[self._current_object_idx]
        obj = self._rest[self._current_object_idx]
        anchor = self._anchor(env, name)
        zg = anchor[:, 2] + _tb._GRASP_Z_OFFSET  # approach height of the hand the state machine asks for (phase 1); below the table contact height
        # the yaw the state machine will grasp with (it draws its own +-0.15 rad jitter once and caches it)
        self._gripper_down_quat_w(obj[:, 3:7].clone(), n, dev, obj.dtype, yaw_offset=_tb._GRASP_YAW_OFFSET_PER_OBJECT.get(name, 0.0))
        yaw_g = self._gripper_down_yaw_w.clone()
        # fingertip clearance: hand height at which the fingertips are 1 cm above the block top
        robot = env.scene["robot"]
        rot = _mq(obj[:, 3:7])
        top = obj[:, 2] + (rot[:, 2, :] @ self._verts[name].T).max(dim=1).values  # block top z (world)
        finger_i = robot.find_bodies("panda_leftfinger")[0][0]
        d_tip = (self._ee_pos_w(robot)[:, 2] - robot.data.body_pos_w[:, finger_i, 2]) + self._FINGER_LEN  # hand z - fingertip z (hand at the rest pose, pointing down)
        z_c = top + 0.01 + d_tip
        # the hand cannot go below the height where the fingertips touch the table: the state machine's approach target is lower and its grasp
        # presses the fingers on the table. The clips end their path 3 mm above that contact height and let the normal grasp phase do the rest.
        # end point of the path = contact height - 1.5 cm: like the state machine, whose step clamp keeps its target ~1.8 cm ahead of the hand, the hand presses
        # on the table/ledge; without this preload the closing fingers slide the hand sideways instead of gripping (first test with the end at the contact height)
        z_end = torch.maximum(zg, torch.full_like(zg, _CONTACT_Z[name] - _PRELOAD))
        h_cap = obj[:, 2] + _tb._HOVER_Z_OFFSET - z_end  # the expert's own hover height: the arm reaches a downward hand pose up to there (higher starts fail the IK)
        c = z_c - z_end
        # sample the start (per round: one height class, per env: offset, direction, yaw error)
        h_r = float(rng.uniform(0.08, min(0.24, float(h_cap.min()) - 0.005)))
        h, r, ang, e_yaw = (torch.tensor(x, dtype=torch.float32, device=dev) for x in sample_round(rng, n, h_r))
        h = torch.minimum(h, h_cap - 0.005)
        h_min = c + 0.015 + 0.015  # the descent from the start to the clearance must be at least 1.5 cm after the margin
        h_raised = h < h_min
        h = torch.maximum(h, h_min)
        self._cfg = {"h": h, "r": r, "ang": ang, "e_yaw": e_yaw, "c": c, "d_tip": d_tip, "top_rel": top - obj[:, 2], "h_raised": h_raised}
        ok_h = h <= h_cap
        steps, z_rel, w, tau_c = plan_round(h.cpu().numpy(), r.cpu().numpy(), c.cpu().numpy())
        self._T = steps
        self._z_rel = torch.tensor(z_rel, dtype=torch.float32, device=dev)
        self._w = torch.tensor(w, dtype=torch.float32, device=dev)
        self._off = torch.stack([r * torch.cos(ang), r * torch.sin(ang)], dim=-1)
        self._yaw_g, self._e_yaw = yaw_g, e_yaw
        # start pose: anchor + offset, height zg + h, yaw error, open fingers
        start = anchor.clone()
        start[:, :2] += self._off
        start[:, 2] = z_end + h
        self._z_end = z_end
        ik_err = self._set_arm(env, start, yaw_g + e_yaw, 0.04)
        # a start the IK cannot reach: the gripper is symmetric under a turn of pi, try the flipped yaw (the state machine then grasps with the flipped yaw too)
        flipped = torch.zeros(n, dtype=torch.bool, device=dev)
        bad = ik_err > self._IK_TOL
        if bool(bad.any()):
            ik2 = self._set_arm(env, start, torch.where(bad, yaw_g + math.pi, yaw_g) + e_yaw, 0.04)
            flipped = bad & (ik2 < self._IK_TOL)
            yaw_g = torch.where(flipped, yaw_g + math.pi, yaw_g)
            self._gripper_down_yaw_w = torch.where(flipped, self._gripper_down_yaw_w + math.pi, self._gripper_down_yaw_w)
            ik_err = torch.where(bad, ik2, ik_err)
            self._yaw_g = yaw_g
        self._flipped = flipped
        for o, rr in zip([*blocks, env.scene[_tb._STORAGE_BOX_NAME]], [*self._rest, box_rest]):
            o.write_root_state_to_sim(rr)
        env.scene.write_data_to_sim()
        self._start, self._start_quat = start, _tb.quat_from_euler_xyz(torch.full((n,), math.pi, device=dev), torch.zeros(n, device=dev), yaw_g + e_yaw)
        n_use = n
        self._valid = (ik_err < self._IK_TOL) & ok_h
        self._lost = torch.zeros(n, dtype=torch.bool, device=dev)
        self._ik_err = ik_err
        self._z_c, self._zg0 = z_c, zg
        self._err_top = torch.full((n,), float("nan"), device=dev)
        self._z_top_seen = torch.zeros(n, dtype=torch.bool, device=dev)
        self._min_z = self._ee_pos_w(robot)[:, 2].clone()
        self._max_rise = torch.zeros(n, device=dev)
        self._lift_max = torch.zeros(n, device=dev)
        self._rest_z = self._rest[self._current_object_idx][:, 2].clone()
        self._obj_start = (obj[:, :3] - env.scene.env_origins).clone()
        self._phase_steps = {}
        self._grasp, self._prev_ee, self._rest_n, self._near_n = None, None, 0, 0
        self._base = None
        try:
            self._base = int(env.recorder_manager._dataset_file_handler.get_num_episodes())
        except Exception:
            pass
        print(f"[aim] start IK error mm {[round(1000 * x, 1) for x in ik_err.tolist()]}; invalid {(~self._valid).nonzero().squeeze(-1).tolist()}", flush=True)
        print(f"[aim] top_rel cm {[round(100 * x, 1) for x in self._cfg['top_rel'].tolist()]} d_tip cm {[round(100 * x, 1) for x in d_tip.tolist()]} "
              f"end z {[round(float(x), 3) for x in z_end.tolist()]} clearance c cm {[round(100 * x, 1) for x in c.tolist()]} h cm {[round(100 * x, 1) for x in h.tolist()]} (raised {h_raised.nonzero().squeeze(-1).tolist()})", flush=True)
        print(f"[aim] offset cm {[round(100 * x, 1) for x in r.tolist()]} angle deg {[round(math.degrees(x)) for x in ang.tolist()]} "
              f"yaw err {[round(x, 2) for x in e_yaw.tolist()]} -> path {steps} steps ({steps / 60:.2f} s)", flush=True)

    # -- state machine -------------------------------------------------------------------------------------
    def pre_step(self, env):
        self._env = env
        if self._pending:
            self._apply_start(env)
            self._pending = False
        for nm, r0 in zip(_tb._OBJECT_NAMES, self._rest):  # a fallen block fails only its own env
            low = env.scene[nm].data.root_pos_w[:, 2] < 0.2
            if low.any():
                ids = low.nonzero().squeeze(-1)
                env.scene[nm].write_root_state_to_sim(r0[ids], env_ids=ids)
                print(f"[aim] {nm} fell in envs {ids.tolist()}", flush=True)
                self._lost |= low
        self._track(env)
        if self._DBG is not None:
            self._dbg_frame(env)
            self._trace_step(env)

    def _track(self, env):
        robot = env.scene["robot"]
        ee = self._ee_pos_w(robot)
        name = _tb._OBJECT_NAMES[self._current_object_idx]
        if self._stage <= 2:
            self._max_rise = torch.maximum(self._max_rise, ee[:, 2] - self._min_z)
            self._min_z = torch.minimum(self._min_z, ee[:, 2])
            if self._stage >= 1:
                hit = (~self._z_top_seen) & (ee[:, 2] <= self._z_c + 0.0005)
                if hit.any():
                    a = self._anchor(env, name)
                    self._err_top = torch.where(hit, (ee[:, :2] - a[:, :2]).norm(dim=-1), self._err_top)
                    self._z_top_seen |= hit
        else:
            self._lift_max = torch.maximum(self._lift_max, env.scene[name].data.root_pos_w[:, 2] - self._rest_z)

    def _trace_step(self, env):
        """AIM_DEBUG only: one row per step and env: stage, step in stage, hand xyz, block xyz, finger sum, anchor xyz, hand quat, block quat (env frame)."""
        robot = env.scene["robot"]
        name = _tb._OBJECT_NAMES[self._current_object_idx]
        o = env.scene.env_origins
        d = env.scene[name].data
        row = torch.cat([torch.full((env.num_envs, 1), float(self._stage), device=env.device), torch.full((env.num_envs, 1), float(self._k), device=env.device),
                         self._ee_pos_w(robot) - o, d.root_pos_w - o, robot.data.joint_pos[:, -2:].sum(-1, keepdim=True), self._anchor(env, name) - o,
                         self._ee_quat_w(robot), d.root_quat_w], dim=-1)
        self._trace.append(row.cpu().numpy())

    def _held(self, env):
        robot = env.scene["robot"]
        name = _tb._OBJECT_NAMES[self._current_object_idx]
        obj = env.scene[name].data.root_pos_w
        rise = obj[:, 2] - self._rest_z
        near = (obj - self._ee_pos_w(robot)).norm(dim=-1) < 0.12
        apart = robot.data.joint_pos[:, -2:].sum(dim=-1) > 0.006
        return (self._lift_max > 0.05) & (rise > 0.05) & near & apart

    def success_mask(self, env):
        if self._valid is None:
            return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        # a clip whose hand rose more than 2 cm before the grasp is not saved (a rare jump of the arm right after the start pose was set: 1 clip in 36)
        mask = self._valid & ~self._lost & self._held(env) & (self._max_rise < 0.02)
        if not self._log_done:
            self._log_done = True
            self._write_log(env, mask)
        return mask

    def _write_log(self, env, mask):
        ok = mask.tolist()
        rank, rows = 0, []
        name = _tb._OBJECT_NAMES[self._current_object_idx]
        held = self._held(env).tolist()
        rise = (env.scene[name].data.root_pos_w[:, 2] - self._rest_z).tolist()
        dist = (env.scene[name].data.root_pos_w - self._ee_pos_w(env.scene["robot"])).norm(dim=-1).tolist()
        for e in range(env.num_envs):
            c = self._cfg
            row = {"round": self._round, "env": e, "scenario": self._letter, "next_block": name,
                   "offset_xy_cm": [round(100 * float(c["r"][e] * math.cos(float(c["ang"][e]))), 2), round(100 * float(c["r"][e] * math.sin(float(c["ang"][e]))), 2)],
                   "offset_cm": round(100 * float(c["r"][e]), 2), "offset_angle_deg": round(math.degrees(float(c["ang"][e])), 1),
                   "height_cm": round(100 * float(c["h"][e]), 2), "h_raised": bool(c["h_raised"][e]), "yaw_error_rad": round(float(c["e_yaw"][e]), 3),
                   "block_pos": [round(float(x), 4) for x in self._obj_start[e]], "clearance_cm": round(100 * float(c["c"][e]), 2),
                   "ik_err_mm": round(1000 * float(self._ik_err[e]), 2), "valid": bool(self._valid[e]), "fell": bool(self._lost[e]),
                   "err_at_top_mm": None if bool(torch.isnan(self._err_top[e])) else round(1000 * float(self._err_top[e]), 2),
                   "max_rise_before_grasp_mm": round(1000 * float(self._max_rise[e]), 2), "lift_max_cm": round(100 * float(self._lift_max[e]), 2),
                   "rise_end_cm": round(100 * rise[e], 2), "hand_block_cm": round(100 * dist[e], 2), "held": bool(held[e]),
                   "path_steps": self._T, "yaw_flipped": bool(self._flipped[e]), "yaw_g_rad": round(float(self._yaw_g[e]), 3), "success": bool(ok[e]), "dataset_episode": None}
            if self._grasp is not None:
                row.update({"settle_steps": self._grasp["settle_steps"], "z_above_end_mm_at_grasp": round(float(self._grasp["z_above_end_mm"][e]), 1),
                            "xy_err_mm_at_grasp": round(float(self._grasp["xy_err_mm"][e]), 1), "speed_cm_s_at_grasp": round(float(self._grasp["speed_cm_s"][e]), 1)})
            rows.append(row)
        for e in range(len(ok)):  # the recorder saves the successful envs of a round in env order
            if ok[e]:
                if self._base is not None:
                    rows[e]["dataset_episode"] = self._base + rank
                rank += 1
        repo = getattr(args_cli, "lerobot_dataset_repo_id", None)
        path = _RP("datasets") / repo / "meta" if (args_cli.record and repo) else _RP("logs_r5")
        path.mkdir(parents=True, exist_ok=True)
        with (path / "aim_source.jsonl").open("a") as f:
            for r in rows:
                f.write(_aj.dumps(r) + "\\n")
        for e, (cw, s) in self._dbg_w.items():
            cw.mux(s.encode())
            cw.close()
            (self._DBG / f"r{self._round}_e{e}.tmp.mp4").rename(self._DBG / f"r{self._round}_e{e}_{self._letter}_{'ok' if ok[e] else 'fail'}.mp4")
        self._dbg_w = {}
        if self._DBG is not None and self._trace:
            import numpy as np
            self._DBG.mkdir(parents=True, exist_ok=True)
            np.save(self._DBG / f"trace_r{self._round}.npy", np.stack(self._trace).astype(np.float32))
        print(f"[aim] round {self._round} done: saved {sum(ok)}/{len(ok)}; held {sum(held)}; fell {int(self._lost.sum())}; invalid {int((~self._valid).sum())}", flush=True)

    def _dbg_frame(self, env):
        import av
        import numpy as np

        self._dbg_n += 1
        if self._dbg_n % 4:
            return
        img = [env.scene[k].data.output["rgb"][:, ::2, ::2, :3].cpu().numpy().astype(np.uint8) for k in ("front", "wrist")]
        for e in range(env.num_envs):
            if e not in self._dbg_w:
                self._DBG.mkdir(parents=True, exist_ok=True)
                cw = av.open(str(self._DBG / f"r{self._round}_e{e}.tmp.mp4"), "w")
                s = cw.add_stream("libx264", rate=15)
                s.width, s.height, s.pix_fmt, s.options = 640, 240, "yuv420p", {"crf": "26", "preset": "veryfast"}
                self._dbg_w[e] = (cw, s)
            cw, s = self._dbg_w[e]
            cw.mux(s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(np.concatenate([img[0][e], img[1][e]], axis=1)), format="rgb24")))

    def _joint_position_franka_action(self, env, target_pos_w, target_quat_w, gripper_cmd):
        self._tgt, self._tq = target_pos_w.clone(), target_quat_w.clone()
        return super()._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)

    def get_action(self, env):
        self._env = env
        if self._stage >= 3:
            return super().get_action(env)
        robot, n, dev = env.scene["robot"], env.num_envs, env.device
        robot.write_joint_damping_to_sim(damping=10.0)
        name = _tb._OBJECT_NAMES[self._current_object_idx]
        anchor = self._anchor(env, name)
        if self._stage == 0:
            pos, quat = self._start, self._start_quat
        else:
            kv = self._T if self._stage == 2 else min(self._k + _LEAD, self._T)
            kh = self._T if self._stage == 2 else min(self._k + _LEAD_H, self._T)
            wk = self._w[:, kh]
            pos = anchor.clone()
            pos[:, :2] += self._off * wk.unsqueeze(-1)
            z_cmd = self._z_end + self._z_rel[:, kv]
            # gate: while the measured sideways error is > AIM_GATE_MM (default 3.2 mm, the hand's steady tracking error is ~2 mm) the hand is not commanded below 4.5 cm over the fingertip clearance height (the hand coasts
            # ~3.5 cm further because of its lag), and never commanded upwards
            ee = self._ee_pos_w(robot)
            lat = (ee[:, :2] - anchor[:, :2]).norm(dim=-1)
            floor = torch.minimum(ee[:, 2], self._z_c + 0.045)
            z_cmd = torch.where(lat > _GATE_LAT, torch.maximum(z_cmd, floor), z_cmd)
            pos[:, 2] = z_cmd
            quat = _tb.quat_from_euler_xyz(torch.full((n,), math.pi, device=dev), torch.zeros(n, device=dev), self._yaw_g + self._e_yaw * wk)
        return self._joint_position_franka_action(env, pos, quat, _tb._constant_gripper(n, dev, _tb._GRIPPER_OPEN))

    def advance(self):
        if self._episode_done:
            return
        if self._stage <= 2:
            self._k += 1
            if self._stage == 0 and self._k >= self._HOLD:
                self._stage, self._k = 1, 0
            elif self._stage == 1 and self._k >= self._T:
                self._stage = 2  # wait for the arrival at the end point, then the normal grasp phase
                self._k, self._prev_ee, self._rest_n, self._near_n = 0, None, 0, 0
            elif self._stage == 2:
                # wait until the hand has really arrived (the arm lags the command), at most 90 steps
                v = self._valid & ~self._lost
                ee = self._ee_pos_w(self._env.scene["robot"])
                err = (self._tgt - ee).norm(dim=-1)
                spd = (ee - self._prev_ee).norm(dim=-1) * 60.0 if self._prev_ee is not None else torch.full_like(err, 1.0)
                self._prev_ee = ee.clone()
                self._rest_n = self._rest_n + 1 if bool((spd[v] < 0.035).all()) else 0
                lat = (ee[:, :2] - self._anchor(self._env, _tb._OBJECT_NAMES[self._current_object_idx])[:, :2]).norm(dim=-1)
                self._near_n = self._near_n + 1 if (not bool(v.any()) or (bool((err[v] < 0.022).all()) and bool((lat[v] < 0.008).all()))) else 0
                anc = self._anchor(self._env, _tb._OBJECT_NAMES[self._current_object_idx])
                # arrived = the hand has been within 22 mm of the end point (it presses on the table/ledge, the end point lies 1.5 cm below the contact height) and 8 mm sideways (the contact jitters it by 3-5 mm) for 6 steps, or at rest (< 3.5 cm/s) within 40 mm for 15 steps
                ok = (not bool(v.any())) or self._near_n >= 6 or (self._rest_n >= 15 and bool((err[v] < 0.04).all()))
                if ok or self._k >= 90:
                    self._stage, self._step_count = 3, 0
                    self._event = self._current_object_idx * _tb._PHASES_PER_OBJECT + 2  # grasp phase
                    anc = self._anchor(self._env, _tb._OBJECT_NAMES[self._current_object_idx])
                    self._grasp = {"settle_steps": self._k, "z_above_end_mm": 1000 * (ee[:, 2] - self._z_end), "xy_err_mm": 1000 * (ee[:, :2] - anc[:, :2]).norm(dim=-1), "speed_cm_s": 100 * spd}
            return
        super().advance()
        # clip end: the first 30 steps of the move above the box (phase 4) after the lift
        if self._event >= self._current_object_idx * _tb._PHASES_PER_OBJECT + 4 and self._step_count >= 30:
            self._episode_done = True


TASK_REGISTRY["HCIS-ToyBlocksCollection-SingleArm-v0"] = (_AimStateMachine, "keyboard")

'''
_src = _SRC.read_text()
_a = "class RateLimiter:\n"
assert _src.count(_a) == 1, "generate.py changed"
exec(compile(_src.replace(_a, _HOOK + _a), str(_SRC), "exec"))
