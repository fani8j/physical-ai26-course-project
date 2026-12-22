"""lerobot-train with one in-memory fix (nothing in site-packages is edited): SmolVLA padding mask.

SmolVLAPolicy.forward (LeRobot 0.4.4) reads batch["actions_id_pad"], but LeRobotDataset delivers "action_is_pad" (True for the
chunk steps after the end of an episode, whose action is a copy of the last one). The key never matches, so those filler steps are
trained as real "hold still" targets. With short clips that teaches freezing. This launcher wraps SmolVLAPolicy.forward so that
actions_id_pad = action_is_pad whenever "action_is_pad" is present and "actions_id_pad" is not; the batch dict of the caller is not changed.

Usage: the same arguments as lerobot-train, e.g.  .venv/bin/python my_tools/train_patched.py --dataset.repo_id=... --steps=20000 ...
Loss averaging is left as LeRobot does it: forward multiplies the per-step losses by the in-episode mask and then takes the mean over
ALL B x chunk x max_action_dim elements, so masked zeros stay in the denominator (a batch with padding gets a smaller loss value and the
valid steps a proportionally smaller gradient than with a mean over valid steps only; the gradient of padded steps is exactly zero).
"""
import functools
import sys


def patch():
    from lerobot.policies.smolvla import modeling_smolvla as m

    cls = m.SmolVLAPolicy
    if getattr(cls.forward, "_pad_patched", False):
        return
    orig = cls.forward

    @functools.wraps(orig)
    def forward(self, batch, noise=None, time=None, reduction="mean"):
        if "actions_id_pad" not in batch and "action_is_pad" in batch:
            if not getattr(forward, "_told", False):
                print("[train_patched] SmolVLAPolicy.forward: actions_id_pad := action_is_pad", flush=True)
                forward._told = True
            batch = {**batch, "actions_id_pad": batch["action_is_pad"]}
        return orig(self, batch, noise=noise, time=time, reduction=reduction)

    forward._pad_patched = True
    cls.forward = forward


if __name__ == "__main__":
    patch()
    from lerobot.scripts.lerobot_train import main

    sys.exit(main())
