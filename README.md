<div align="center">
    <h1>GW-Dreamer</h1>
</div>

Code for the paper [Multimodal dreaming: a global workspace approach to world model-based reinforcement learning](https://ieeexplore.ieee.org/abstract/document/11826517) (Maytié, Bertin Johannet and Van Rullen, IEEE Transactions on Neural Networks and Learning Systems, 2026).

GW-Dreamer is a [DreamerV3](https://arxiv.org/abs/2301.04104)-style agent whose world model works on the latent state of a multimodal **Global Workspace** (GW) built with [Shimmer](https://github.com/ruflab/shimmer). The GW fuses a visual and an attribute (state) modality, and is either pretrained and frozen, or trained end-to-end with the agent.

Experiments cover three environments, all following the [Gymnasium](https://gymnasium.farama.org/) API:

* **Simple Shapes**: a 2D shape to move and rotate towards a target.
* **Robodesk**: robotic manipulation tasks ([RoboDesk](https://github.com/google-research/robodesk)).
* **Meta-World**: robotic manipulation tasks ([Meta-World](https://github.com/Farama-Foundation/Metaworld)).

## Installation

Requirements: Python 3.11, and a CUDA GPU (several parts of the code run on `cuda` directly).

```bash
git clone https://github.com/leopoldmt/GW_Dreamer.git
cd GW_Dreamer
pip install -e .
```

This installs `gw_dreamer` and the local packages in `packages/`, with all dependency versions used for the paper (`gymnasium==1.1.1`, `metaworld==3.0.0`, `mujoco==3.3.3`, ...).

The packages in `packages/` are installed as regular (non-editable) copies. If you modify one of them, reinstall it, or install it in editable mode for development:

```bash
pip install -e packages/shimmer-robodesk   # for instance
```

On a machine without a display, MuJoCo (Robodesk, Meta-World) needs an offscreen renderer:

```bash
export MUJOCO_GL=egl
```

## Repository structure

```
gw_dreamer/
├── dreamer.py, world_model.py     # GW-Dreamer agent and world model
├── config/                        # experiment configs (YAML)
├── scripts/                       # training and evaluation scripts
└── utils/                         # replay buffer, logger, environment wrappers
packages/
├── shimmer                        # Global Workspace library (ruflab/shimmer)
├── shimmer-ssd                    # Simple Shapes domain modules
├── shimmer-robodesk               # Robodesk / Meta-World domain modules
├── robodesk-dataset               # Robodesk dataset utilities
├── rl-simple-shapes               # Simple Shapes environment
└── robodesk                       # RoboDesk environment, modified (see packages/robodesk/NOTICE)
```

## Training

| Environment | Global Workspace | Script | Config |
|---|---|---|---|
| Simple Shapes | pretrained, frozen | `train_dreamer_simple_shapes.py` | `train_gw_dreamer_simple_shapes.yaml` |
| Simple Shapes | trained end-to-end | `train_dreamer_gw_simple_shapes.py` | `train_gw_dreamer_gw_simple_shapes.yaml` |
| Simple Shapes | pretrained, frozen (PPO baseline) | `train_ppo_simple_shapes.py` | `train_gw_dreamer_simple_shapes.yaml` |
| Robodesk | pretrained, frozen | `train_dreamer_robodesk.py` | `train_gw_dreamer_robodesk.yaml` |
| Robodesk | trained end-to-end | `train_dreamer_gw_robodesk.py` | `train_gw_dreamer_gw_robodesk.yaml` |
| Meta-World | trained end-to-end | `train_dreamer_gw_robodesk.py` | `train_gw_dreamer_gw_metaworld.yaml` |

For example:

```bash
python gw_dreamer/scripts/train_dreamer_simple_shapes.py
```

`train_dreamer_gw_robodesk.py` trains on Robodesk or Meta-World depending on the `env` field of its config file; set the `CONFIG_FILE` constant at the top of the script to `train_gw_dreamer_gw_robodesk.yaml` or `train_gw_dreamer_gw_metaworld.yaml`. The task is set by the `task` field (a Robodesk task such as `push_green`, or a Meta-World environment name such as `reach-wall-v3`).

Any config value can be overridden from the command line with `key=value` arguments:

```bash
python gw_dreamer/scripts/train_dreamer_gw_robodesk.py task=open_slide wandb.enabled=False
```

A `gw_dreamer/config/local.yaml` file, if present, is loaded after the experiment config and can hold machine-specific values (for instance `shimmer.dataset.path`).

Training is logged to [Weights & Biases](https://wandb.ai/) when `wandb.enabled` is true (set your entity in `wandb.entity`). The best Dreamer agent is saved to `ckpt/best_dreamer_<wandb_run_id>.pth` (`ckpt/best_dreamer_local.pth` without wandb), and PPO models to `ckpt/ppo_<run_id>.zip`.

## Evaluation

Evaluation scripts run 20 episodes (one seed per episode) and write one CSV row per episode to `results/csv/`. Their settings (checkpoint path, number of seeds, ablated modality, ...) are constants at the top of each script.

| Script | Evaluates |
|---|---|
| `eval_dreamer_simple_shapes_ablation.py` | Dreamer on Simple Shapes, with one modality removed |
| `eval_ppo_simple_shapes_ablation.py` | PPO on Simple Shapes, with one modality removed |
| `eval_dreamer_gw_robodesk.py` | end-to-end GW-Dreamer on Robodesk / Meta-World |
| `eval_dreamer_gw_robodesk_ablation.py` | end-to-end GW-Dreamer on Robodesk / Meta-World, with one modality removed |

In the ablation scripts, `DISCARD_MODALITY` (`vision`, `attr` or `none`) sets the weight of the removed modality to 0 in the GW fusion, the other modality getting a weight of 1. With `none`, both modalities are fused with equal weights, as during training.

## Pretraining the domain modules and the Global Workspace

The pretrained visual and attribute modules and Global Workspaces come from the `shimmer-ssd` (Simple Shapes) and `shimmer-robodesk` (Robodesk) packages, which contain their own training scripts and configs (`packages/<package>/scripts/` and `packages/<package>/config/`).

## Citation

```bibtex
@article{maytie2026multimodal,
  title={Multimodal dreaming: a global workspace approach to world model-based reinforcement learning},
  author={Mayti{\'e}, L{\'e}opold and Johannet, Roland Bertin and VanRullen, Rufin},
  journal={IEEE Transactions on Neural Networks and Learning Systems},
  year={2026},
  publisher={IEEE}
}
```

## License

This code is released under the MIT License (see `LICENSE`). The packages in `packages/` keep their own licenses; `packages/robodesk` is a modified copy of RoboDesk, under the Apache License 2.0.
