"""CPU proof for my_tools/train_patched.py: real r5 samples near the end of episodes, real r5 checkpoint, fixed noise and time.
Run: CUDA_VISIBLE_DEVICES= .venv/bin/python my_tools/test_train_patched.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
torch.set_num_threads(4)
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

CKPT, ROOT = "checkpoints/smolvla_toyblocks_r5", "datasets/fanii1/toyblocks_r5"
cfg = PreTrainedConfig.from_pretrained(CKPT)
cfg.device = "cpu"
meta = LeRobotDatasetMetadata("fanii1/toyblocks_r5", root=ROOT)
ds = LeRobotDataset("fanii1/toyblocks_r5", root=ROOT, delta_timestamps=resolve_delta_timestamps(cfg, meta))
policy = SmolVLAPolicy.from_pretrained(CKPT, config=cfg).eval()
pre, _ = make_pre_post_processors(cfg, pretrained_path=CKPT, preprocessor_overrides={"device_processor": {"device": "cpu"}})
e0 = meta.episodes[0]
end = int(e0["dataset_to_index"])
idx = [end - 1, end - 8, end - 25, end // 2]  # 3 samples whose 50-step chunk runs past the end, 1 in the middle
batch = pre(torch.utils.data.default_collate([ds[i] for i in idx]))
pad = batch["action_is_pad"]
print("action_is_pad:", pad.dtype, tuple(pad.shape), pad.device, "padded steps per sample:", pad.sum(1).tolist())
print("action:", batch["action"].dtype, tuple(batch["action"].shape), "keys has actions_id_pad before:", "actions_id_pad" in batch)
g = torch.Generator().manual_seed(0)
noise = torch.randn(len(idx), cfg.chunk_size, cfg.max_action_dim, generator=g)
time = torch.rand(len(idx), generator=g) * 0.999 + 0.001


def run(b):
    with torch.no_grad():
        return policy.forward(b, noise=noise, time=time)[1]


before = run(batch)
import train_patched

train_patched.patch()
after = run(batch)
print("unpatched loss_dict:", {k: round(v, 6) for k, v in before.items()})
print("patched   loss_dict:", {k: round(v, 6) for k, v in after.items()})
assert "losses_after_in_ep_bound" not in before and "losses_after_in_ep_bound" in after
# padded steps contribute exactly zero: change the action at padded steps, the patched loss must not move; the unpatched one does
b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
b2["action"][pad] += 5.0
after2 = run(b2)
train_patched_off = policy.forward.__wrapped__  # the original forward
with torch.no_grad():
    before2 = train_patched_off(policy, b2, noise=noise, time=time)[1]
print("perturb padded actions: patched loss", round(after["loss"], 9), "->", round(after2["loss"], 9),
      "| unpatched loss", round(before["loss"], 9), "->", round(before2["loss"], 9))
assert after["loss"] == after2["loss"] and before["loss"] != before2["loss"]
# gradient of padded steps is zero: d loss / d action at padded positions via the target (u_t = noise - actions)
a = batch["action"].clone().requires_grad_(True)
b3 = {k: v for k, v in batch.items()}
b3["action"] = a
policy.zero_grad()
loss = policy.forward(b3, noise=noise, time=time)[0]
loss.backward()
gpad = a.grad[pad].abs().max().item() if a.grad is not None else None
gval = a.grad[~pad][:, :8].abs().max().item() if a.grad is not None else None
print("max |d loss / d action| at padded steps:", gpad, "| at valid steps (first 8 dims):", gval)
print("batch not modified by the wrapper:", "actions_id_pad" not in batch)
print("OK")
