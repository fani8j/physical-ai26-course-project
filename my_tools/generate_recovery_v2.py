"""Record recovery demonstrations: scripts/datagen/generate.py with episodes that start just after a missed grasp.

Same flags as generate.py. REC_PLAN (env var) is a comma list of round scenarios, used in order and repeated:
"<blocks already in the box>:<start>", e.g. "GB:near,GB:carry,-:near,B:near".
  near   the empty, closed gripper is low beside the next block (the moment right after a miss)
  carry  the empty, closed gripper is on its way to the box, or above it (the empty trip)
The start state is set before the first recorded frame, so no miss is ever recorded, only its correction:
lift, reopen, go back, grasp, and finish the task with the normal phases. All envs of a round share one
scenario because the state machine runs them in lockstep; positions, light and wording still differ per env.

v2 (fix for the freezing seen with v1): the first move above the block takes a time proportional to its distance
(15 cm/s, at least 0.5 s) instead of always 250 steps; "carry" envs of a round start at a similar point of the way, so
one shared duration fits all. Also, a block that falls off the table only fails its own env, not the whole round.
"""
import os as _ro
from pathlib import Path as _RP

_SRC = _RP(__file__).resolve().parent.parent / "scripts" / "datagen" / "generate.py"

_HOOK = '''
import simulator.datagen.state_machine.toy_blocks_collection as _tb
from isaaclab.utils.math import quat_from_euler_xyz as _qe, quat_mul as _qm


class _RecoveryStateMachine(ToyBlocksCollectionStateMachine):
    _PLAN = [p.split(":") for p in os.environ["REC_PLAN"].split(",")]
    _LETTER = {"G": 0, "B": 1, "R": 2}
    _HOLD, _CLOSED, _RISE = 5, 35, 50  # recorder skips 5 frames; gripper reopens after _CLOSED; rise ends at _RISE

    def __init__(self):
        super().__init__()
        self._round, self._pre, self._pending, self._skip = -1, 0, False, set()

    def reset(self):
        super().reset()
        self._round += 1
        done, self._kind = self._PLAN[self._round % len(self._PLAN)]
        self._skip = {self._LETTER[c] for c in done if c in self._LETTER}
        assert len(self._skip) < 3 and self._kind in ("near", "carry")
        self._current_object_idx = min(set(range(3)) - self._skip)
        self._event = self._current_object_idx * _tb._PHASES_PER_OBJECT
        self._pre, self._pending, self._lost = 0, True, None
        self._events_dt = list(_tb._PHASE_DURATIONS_PER_OBJECT) * len(_tb._OBJECT_NAMES)
        print(f"[recovery] round {self._round}: in box {done}, start {self._kind}", flush=True)

    # -- start state ---------------------------------------------------------------------------------------
    def _settle(self, env, steps):
        for _ in range(steps):
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)

    def _set_arm(self, env, pos_w, yaw, finger):
        """Differential IK by teleporting the arm; returns the remaining position error per env."""
        robot, n = env.scene["robot"], env.num_envs
        down = _qe(torch.full((n,), math_pi, device=env.device), torch.zeros(n, device=env.device), yaw)
        q = self._rest_joint_pos.clone()
        q[:, 7:] = finger
        inv = _tb.quat_inv(robot.data.root_quat_w)
        for it in range(90):
            robot.write_joint_state_to_sim(position=q, velocity=torch.zeros_like(q))
            robot.set_joint_position_target(q)
            self._settle(env, 1)
            err = pos_w - self._ee_pos_w(robot)
            if it == 89:
                break
            rot = _tb.axis_angle_from_quat(_tb._shortest_quat(_tb.quat_mul(down, _tb.quat_inv(self._ee_quat_w(robot)))))
            delta = torch.cat([_tb._clamp_delta(_tb.quat_apply(inv, err), 0.05),
                               _tb._clamp_delta(_tb.quat_apply(inv, rot), 0.2)], dim=-1)
            arm = q[:, self._arm_joint_ids] + self._compute_delta_joint_pos(delta, self._ee_jacobian_root(robot))
            q[:, self._arm_joint_ids] = self._clamp_arm_joint_pos(robot, arm)
        return err.norm(dim=-1)

    def _apply_start(self, env):
        n, dev = env.num_envs, env.device
        u = lambda lo, hi, *s: torch.empty(n, *s, device=dev).uniform_(lo, hi)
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
            elif i == self._current_object_idx:  # a miss nudges and turns the block
                pose[:, :2] += u(-0.01, 0.01, 2)
                turn = _qe(torch.zeros(n, device=dev), torch.zeros(n, device=dev), u(-0.4, 0.4))
                pose[:, 3:7] = _qm(turn, pose[:, 3:7])
            o.write_root_pose_to_sim(pose)
            o.write_root_velocity_to_sim(zero)
        self._settle(env, 60)
        rest = [o.data.root_state_w.clone() for o in blocks]
        box_rest = env.scene[_tb._STORAGE_BOX_NAME].data.root_state_w.clone()

        name = _tb._OBJECT_NAMES[self._current_object_idx]
        obj = rest[self._current_object_idx]
        anchor = _tb._retreat_xy_toward(obj[:, :3], env.scene["robot"].data.root_pos_w, _tb._GRASP_RETREAT_PER_OBJECT[name])
        anchor[:, :2] += torch.tensor(_tb._GRASP_XY_OFFSET_PER_OBJECT[name], device=dev)
        yaw = _tb._yaw_from_quat_wxyz(obj[:, 3:7]) + _tb._GRASP_YAW_OFFSET_PER_OBJECT[name] + u(-0.3, 0.3)
        if self._kind == "near":
            table = [r for i, r in enumerate(rest) if i not in self._skip]
            pos, ok = anchor.clone(), torch.zeros(n, dtype=torch.bool, device=dev)
            for _ in range(50):  # 3.5-8 cm beside the block, never on top of any block
                ang, rad = u(0, 2 * math_pi), u(0.035, 0.08)
                cand = anchor[:, :2] + torch.stack([rad * ang.cos(), rad * ang.sin()], -1)
                free = torch.stack([(cand - r[:, :2]).norm(dim=-1) > 0.035 for r in table]).all(0)
                take = free & ~ok
                pos[take, :2] = cand[take]
                ok |= free
            pos[:, 2] = obj[:, 2] + u(0.03, 0.12)
        else:
            over = box[:, :3].clone()
            t = (float(torch.rand(1)) * 1.4 + u(-0.08, 0.08)).clamp(0.0, 1.0).unsqueeze(-1)
            pos = (1 - t) * obj[:, :3] + t * over
            pos[:, :2] += u(-0.02, 0.02, 2)
            pos[:, 2] = box[:, 2] + _tb._LIFT_Z_OFFSET - torch.where(t[:, 0] == 1, u(0.0, 0.2), u(0.0, 0.08))
        err = self._set_arm(env, pos, yaw, 0.0)
        for o, r in zip([*blocks, env.scene[_tb._STORAGE_BOX_NAME]], [*rest, box_rest]):
            o.write_root_state_to_sim(r)
        env.scene.write_data_to_sim()
        self._start_pos, self._start_yaw = pos, yaw
        self._rest, self._lost = rest, torch.zeros(n, dtype=torch.bool, device=dev)
        print(f"[recovery] start IK error mm: {[round(1000 * e, 1) for e in err.tolist()]}", flush=True)

    # -- motion --------------------------------------------------------------------------------------------
    def pre_step(self, env):
        if self._pending:
            self._apply_start(env)
            self._pending = False
        # generate.py aborts the round for every env when any block is below z = 0: park it and fail only this env
        for b, r0 in zip(_tb._OBJECT_NAMES, self._rest):
            low = env.scene[b].data.root_pos_w[:, 2] < 0.2
            if low.any():
                ids = low.nonzero().squeeze(-1)
                env.scene[b].write_root_state_to_sim(r0[ids], env_ids=ids)
                print(f"[recovery] {b} fell in envs {ids.tolist()}", flush=True)
                self._lost |= low

    def success_mask(self, env):
        ok = super().success_mask(env)
        return ok if self._lost is None else ok & ~self._lost

    def get_action(self, env):
        if self._pre < self._RISE:
            robot, n = env.scene["robot"], env.num_envs
            robot.write_joint_damping_to_sim(damping=10.0)
            target = self._start_pos.clone()
            if self._kind == "near":
                target[:, 2] += 0.15 * max(0, self._pre - self._HOLD) / (self._RISE - self._HOLD)
            down = _qe(torch.full((n,), math_pi, device=env.device), torch.zeros(n, device=env.device), self._start_yaw)
            grip = _tb._GRIPPER_CLOSE if self._pre < self._CLOSED else _tb._GRIPPER_OPEN
            return self._joint_position_franka_action(env, target, down, _tb._constant_gripper(n, env.device, grip))
        if self._pre == self._RISE:
            self._initial_ee_pos_w = self._ee_pos_w(env.scene["robot"]).clone()
            goal = env.scene[_tb._OBJECT_NAMES[self._current_object_idx]].data.root_pos_w.clone()
            goal[:, 2] += _tb._HOVER_Z_OFFSET
            d = (goal - self._initial_ee_pos_w).norm(dim=-1)
            steps = int(min(max(1 + math.ceil(float(d.max()) / 0.0025), 30), 250))
            self._events_dt[self._event] = steps
            print(f"[recovery] first travel cm {[round(100 * x, 1) for x in d.tolist()]} -> {steps} steps", flush=True)
            self._pre += 1
        return super().get_action(env)

    def advance(self):
        if self._pre < self._RISE and not self._episode_done:
            self._pre += 1
            return
        super().advance()
        while not self._episode_done and self._current_object_idx in self._skip:
            self._event += _tb._PHASES_PER_OBJECT
            self._current_object_idx += 1
            if self._event >= len(self._events_dt):
                self._episode_done = True


import math
from math import pi as math_pi
TASK_REGISTRY["HCIS-ToyBlocksCollection-SingleArm-v0"] = (_RecoveryStateMachine, "keyboard")

'''
_src = _SRC.read_text()
_a = "class RateLimiter:\n"
assert _src.count(_a) == 1, "generate.py changed"
exec(compile(_src.replace(_a, _HOOK + _a), str(_SRC), "exec"))
