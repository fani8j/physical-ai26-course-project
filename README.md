# Learning from Its Own Mistakes: SmolVLA for Toy Blocks Collection

**Group 8, Physical AI, National Yang Ming Chiao Tung University (Fall 2026)**

A simulated Franka arm puts three toy blocks into a storage box. We fine-tune SmolVLA and improve it round by round from its
own test failures. The final model, **r8**, succeeds in **398 of 400** local test runs (99.5%) and scored **100%** on the
course's public leaderboard.

![r8 test run: front camera (left) and wrist camera (right)](docs/images/toyblocks_r8.png)

## Models and data on Hugging Face

| What | Link |
|---|---|
| **Final model: SmolVLA r8** | [fanii1/smolvla_toyblocks_r8](https://huggingface.co/fanii1/smolvla_toyblocks_r8) |
| **Final dataset: r8** (827 episodes) | [fanii1/toyblocks_r8](https://huggingface.co/datasets/fanii1/toyblocks_r8) |
| Earlier datasets | [toyblocks_r7](https://huggingface.co/datasets/fanii1/toyblocks_r7), [toyblocks_r6](https://huggingface.co/datasets/fanii1/toyblocks_r6) |
| Baselines: ACT, Diffusion Policy, SmolVLA on raw data | [cssam](https://huggingface.co/cssam) |
| Baseline dataset d1+d2 (581 episodes) | [cssam/toy_blocks_d1_d2_full](https://huggingface.co/datasets/cssam/toy_blocks_d1_d2_full) |

## Results

| Policy | Training data | Local test (runs) | Public leaderboard |
|---|---|---|---|
| ACT, 80k steps | d1, 220 raw episodes | 92% (50) | 96% |
| ACT, 100k steps | d1+d2, 581 raw episodes | 97.3% (150) | 96% |
| Diffusion Policy, 60k steps | d1+d2, 581 raw episodes | 46% (50) | – |
| SmolVLA on raw data, 30k steps | d1+d2, 581 raw episodes | 76% (50) | – |
| π0.5, 5k steps | r8, 827 episodes | 58% (100) | – |
| SmolVLA r7 | r7, 778 episodes | 98.5% (400) | 98% |
| **SmolVLA r8** | r8, 827 episodes | **99.5% (400)** | **100%** |

Our SmolVLA and π0.5 runs use the official evaluation script (seeds 205–212). The scores on raw data (d1, d1+d2) were measured
by Samuel Perez on separate seeds.

**Data verification:** the r8 dataset meets our specs on all three axes: 75/75 position cells, 16/16 lighting cells, and 419/408
episodes by name/colour. r8 succeeds in 562 of 567 runs that start inside this coverage and in 31 of 33 outside it.

## Our code

| Path | Content |
|---|---|
| `my_specs/toy_blocks/` | Coverage specs for the three generalization axes (r8 meets all of them) |
| `my_tools/generate_*.py`, `collect_*.sh` | Recovery demos, aiming clips and fix-it clips recorded from saved failure states |
| `my_tools/trim_*.py`, `merge_*.py` | Pause trimming and dataset merging |
| `my_tools/train_patched.py`, `train_r8.sh` | Training with the action-padding fix |
| `my_tools/eval_rec.sh`, `paired.py`, `stress_eval.py` | Recorded evaluation, paired comparison, stress test |

Run the final model in the simulator shell (setup: see the course README below):

```bash
hf download fanii1/smolvla_toyblocks_r8 --local-dir checkpoints/smolvla_toyblocks_r8
python scripts/rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-smolvla \
    --policy_checkpoint_path=checkpoints/smolvla_toyblocks_r8 \
    --device=cuda --enable_cameras --headless --eval_rounds=50 --seed=205
```

---

*The original course README follows.*

# Robot Learning from Evaluation Feedback

This repository provides a simulation-based learning framework for robot manipulation, covering three pick-and-place tasks. It includes tools for recording demonstrations in Isaac Lab using a provided state machine or keyboard teleoperation, verifying collected datasets, training imitation-learning policies with LeRobot, and evaluating trained policies using a provided rollout script.

> **Platform:** Linux with an NVIDIA GPU. Simulation runs on the host in the
> simulator environment (`make install-sim`, `make launch-sim`), or optionally
> in a Docker container; training and data verification run in the general
> environment.

**Start here: [Getting Started](docs/getting_started.md).** It walks through
the whole pipeline (setup, recording, verification, training, evaluation, and
diagnosis) and links to the detailed guides below.

## Python environments

Two [uv](https://docs.astral.sh/uv/) environments are kept separate, because
Isaac Sim needs older packages (NumPy 1.26, PyTorch 2.7) than training does.

| | General environment | Simulator environment |
|---|---|---|
| Folder | `.venv` | `.venv-sim` (or the Isaac Lab container) |
| Created by | `make install-gen` | `make install-sim` |
| Activated by | `make launch-gen` (a new shell; `exit` leaves it), or `source .venv/bin/activate` | `make launch-sim` (a new shell; `exit` leaves it), or `source scripts/sim_env.sh` |
| Prompt starts with | `general` | `simulator` |
| Used for | `lerobot-train`, `lerobot-dataset-viz`, `scripts/store.py`, `hf`, `make test` | `scripts/datagen/generate.py`, `scripts/teleop.py`, `scripts/rollout.py`: everything that starts Isaac Sim |

`uv run` inside the simulator shell still uses the general environment, and
prints a harmless `VIRTUAL_ENV ... does not match` warning. Setup is described
in [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine).

## Pipeline

| Step | Runs in | Guide |
|---|---|---|
| 0. Set up the machine | General and simulator environment | [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine) |
| 1. Choose a task | – | [Getting Started §4](docs/getting_started.md#4-step-1-choose-a-task) |
| 2. Record demonstrations | Simulator environment | [Data Collection](docs/data_collection.md) |
| 3. Inspect and verify the dataset | General environment | [Dataset Visualizer](docs/lerobot_dataset_visualizer.md), [Data Verification](docs/data_verification.md) |
| 4. Train a policy | General environment | [LeRobot Training](docs/lerobot_training.md) |
| 5. Evaluate the policy | Simulator environment | [Rollout](docs/rollout.md) |
| 6. Diagnose and iterate | General environment | [Getting Started §9](docs/getting_started.md#9-step-6-diagnose-and-iterate) |

## Documentation

| Document | Content |
|---|---|
| [Getting Started](docs/getting_started.md) | End-to-end walkthrough, key terms, setup, repository layout |
| [Data Collection](docs/data_collection.md) | State machine, keyboard teleoperation, adjustable settings, recorder |
| [LeRobot Dataset Visualizer](docs/lerobot_dataset_visualizer.md) | Inspecting recorded episodes |
| [Data Verification](docs/data_verification.md) | The verification store and the three generalization axes: writing specs, verifying, comparing rollouts, querying with SPARQL |
| [Object Poses: Object Position](docs/object_pose.md) | Axis Object Poses: where the objects start |
| [Image Augmentations: Lighting](docs/image_augmentation.md) | Axis Image Augmentations: light intensity and color temperature |
| [Object Properties: Referencing Objects by Color](docs/object_property.md) | Axis Object Properties: how the task text names the objects |
| [LeRobot Training](docs/lerobot_training.md) | Training flags, multi-GPU, checkpoint layout |
| [Rollout](docs/rollout.md) | Rollout flags, eval files, policy input and output contract |
| [Adding a New Task](docs/adding_new_task.md) | Writing and registering a self-defined task |

## License

MIT — see [LICENSE](LICENSE).
