"""Run scripts/rollout.py unchanged in behaviour, but also save a video and a trajectory per episode.

Same flags as scripts/rollout.py. REC_DIR (env var) sets the output folder. The hooks only read simulator
state: they never step, render, reset or draw random numbers. Each insertion point must match exactly once,
so a changed rollout.py fails loudly instead of recording something wrong.
"""
import json as _rj
import os as _ro
from pathlib import Path as _RP

_SRC = _RP(__file__).resolve().parent.parent / "scripts" / "rollout.py"
_OUT = _RP(_ro.environ.get("REC_DIR", "logs_eval/rec"))
_EVERY = 4  # 60 Hz / 4 = 15 fps
_BLOCKS = ("green_block", "blue_block", "red_block")


class _Recorder:
    def __init__(self):
        _OUT.mkdir(parents=True, exist_ok=True)
        self.start()

    def start(self):
        self.step, self.video, self.rows, self.end_step = 0, {}, {}, {}

    def frame(self, env, obs, done, batch, first):
        import av
        import numpy as np
        import torch
        from isaaclab.utils.math import quat_apply_inverse

        step, self.step = self.step, self.step + 1
        done = done.cpu().numpy()
        for e in range(batch):
            if done[e]:
                self.end_step.setdefault(e, step)
        if step % _EVERY:
            return
        live = [e for e in range(batch) if not done[e]]
        if not live:
            return
        box, robot = env.scene["storage_box"].data, env.scene["robot"]
        org = env.scene.env_origins
        cols = [quat_apply_inverse(box.root_quat_w, env.scene[b].data.root_pos_w - box.root_pos_w) for b in _BLOCKS]
        cols += [env.scene[b].data.root_pos_w - org for b in _BLOCKS]
        hand = robot.body_names.index("panda_hand")
        cols += [robot.data.body_pos_w[:, hand] - org, robot.data.joint_pos[:, -2:]]
        data = torch.cat(cols, dim=1).cpu().numpy()
        front, wrist = (obs[k][:, ::2, ::2, :3].cpu().numpy().astype(np.uint8) for k in ("front", "wrist"))
        for e in live:
            if e not in self.video:
                c = av.open(str(_OUT / f"ep{first + e:02d}.tmp.mp4"), "w")
                s = c.add_stream("libx264", rate=15)
                s.width, s.height, s.pix_fmt, s.options = 640, 240, "yuv420p", {"crf": "26", "preset": "veryfast"}
                self.video[e], self.rows[e] = (c, s), []
            c, s = self.video[e]
            img = np.ascontiguousarray(np.concatenate([front[e], wrist[e]], axis=1))
            c.mux(s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")))
            self.rows[e].append(np.r_[step / 60.0, data[e]])

    def end_round(self, first, batch, success, done, factors, instruction):
        import numpy as np

        with (_OUT / "episodes.jsonl").open("a") as f:
            for e in range(batch):
                status = "succeeded" if success[e] else "failed" if done[e] else "aborted"
                name = f"ep{first + e:02d}"
                if e in self.video:
                    c, s = self.video[e]
                    c.mux(s.encode())
                    c.close()
                    (_OUT / f"{name}.tmp.mp4").rename(_OUT / f"{name}_{status}.mp4")
                    # columns: t | 3 blocks in box frame (9) | 3 blocks env-local (9) | hand env-local (3) | fingers (2)
                    np.save(_OUT / f"{name}.npy", np.asarray(self.rows[e], dtype=np.float32))
                text = instruction[e] if isinstance(instruction, list) else instruction
                f.write(_rj.dumps({"episode": first + e, "status": status, "instruction": text,
                                   "seconds": self.end_step.get(e, self.step) / 60.0, "factors": factors[e]}) + "\n")
        self.start()


def _insert(src, anchor, new):
    assert src.count(anchor) == 1, f"rollout.py changed, anchor found {src.count(anchor)}x: {anchor!r}"
    return src.replace(anchor, new)


_src = _SRC.read_text()
_a = "                actions = policy.get_action(policy_obs_dict).to(env.device)\n"
_src = _insert(_src, _a, "                _REC.frame(env, policy_obs_dict, done_mask, batch, episodes_done)\n" + _a)
_a = "        rollout_log.flush()\n"
_src = _insert(_src, _a, "        _REC.end_round(episodes_done, batch, success_mask, done_mask, round_factors, language_instruction)\n" + _a)
_REC = _Recorder()
exec(compile(_src, str(_SRC), "exec"))
