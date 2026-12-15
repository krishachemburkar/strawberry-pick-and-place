# G1 strawberry pick-and-place

MuJoCo research code for scripted and Soft Actor-Critic (SAC) strawberry manipulation with the Unitree G1.

| Directory | Contents |
| --- | --- |
| [strawberry](strawberry/) | Scripted demonstration versions, scene and control code, and data collection. |
| [strawberry_split_files](strawberry_split_files/) | Modular pick-and-place controller, SAC training and evaluation, and optional LeRobot recording. |
| [harvest_scene](harvest_scene/) | Shared G1 model, meshes, and recording utilities used by both versions. |

The strawberry directories sit next to `harvest_scene/` so their existing asset and recorder imports resolve after cloning.

## Setup

From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Scripted baseline

```sh
cd strawberry_split_files
mjpython strawberry_main.py
```

Use `mjpython` for the interactive viewer on macOS and `python` on Linux. Add `--record` to collect a LeRobot demonstration. Earlier scripted versions are in `strawberry/`.

## SAC training and evaluation

Run these from `strawberry_split_files/` to see the training options and checkpoint arguments:

```sh
python train_sac_strawberry.py --help
python eval_sac_strawberry.py --help
python eval_sac_strawberry_recorded.py --help
```

Generated recordings and training runs are stored locally in ignored directories.
