"""Run the unmodified expert (scripts/datagen/generate.py, no recording) and log, every env step, the panda_hand position,
the fingers and the three block poses (env-local, same columns as rollout_record.py) plus the expert's phase.
Output: $PROBE_OUT/env<k>_round<r>.npy, columns t | event | step | hand(3) | fingers(2) | blocks pos (9) | green quat (4).
Usage: same flags as generate.py, without --record. PROBE_GREEN_OFFSET="dx,dy" (m) replaces the expert's green grasp xy offset (default -0.005,-0.01)."""
import os as _po
from pathlib import Path as _PP
import numpy as _pn
_SRC = _PP(__file__).resolve().parents[1] / "scripts/datagen/generate.py"
_HOOK = '''
import simulator.datagen.state_machine.toy_blocks_collection as _tbm
if _po.environ.get("PROBE_GREEN_OFFSET"):
    _tbm._GRASP_XY_OFFSET_PER_OBJECT["green_block"] = tuple(float(v) for v in _po.environ["PROBE_GREEN_OFFSET"].split(","))
print("[probe] green grasp xy offset", _tbm._GRASP_XY_OFFSET_PER_OBJECT["green_block"], flush=True)

class _ProbeSM(ToyBlocksCollectionStateMachine):
    _OUT = _PP(_po.environ.get("PROBE_OUT", "logs_probe"))
    def __init__(self):
        super().__init__(); self._rows = None; self._round = 0; self._t = 0
    def get_action(self, env):
        a = super().get_action(env)
        r = env.scene["robot"]; org = env.scene.env_origins
        h = r.data.body_pos_w[:, r.body_names.index("panda_hand")] - org
        cols = [h, r.data.joint_pos[:, -2:]] + [env.scene[b].data.root_pos_w - org for b in ("green_block", "blue_block", "red_block")]
        cols.append(env.scene["green_block"].data.root_quat_w)
        x = torch.cat(cols, dim=1).cpu().numpy()
        if self._rows is None: self._rows = [[] for _ in range(x.shape[0])]
        for k in range(x.shape[0]):
            self._rows[k].append(_pn.concatenate([[self._t / 60.0, self._event, self._step_count], x[k]]))
        self._t += 1
        return a
    def reset(self, *args, **kw):
        if self._rows:
            self._OUT.mkdir(parents=True, exist_ok=True)
            for k, rows in enumerate(self._rows):
                _pn.save(self._OUT / f"env{k}_round{self._round}.npy", _pn.asarray(rows, dtype=_pn.float32))
            print(f"[probe] saved round {self._round}", flush=True)
            self._round += 1
        self._rows = None; self._t = 0
        return super().reset(*args, **kw)

TASK_REGISTRY["HCIS-ToyBlocksCollection-SingleArm-v0"] = (_ProbeSM, "keyboard")

'''
_src = _SRC.read_text()
_a = "class RateLimiter:\n"
assert _src.count(_a) == 1, "generate.py changed"
exec(compile(_src.replace(_a, _HOOK + _a), str(_SRC), "exec"))
