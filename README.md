# SAGE

**State-Assisted Guidance for Efficient Visual Reinforcement Learning**

[Method](#method-overview) · [Results](#benchmark-results) · [Installation](docs/installation.md) · [Evaluation](#evaluate-a-checkpoint) · [Training](#train-sage) · [Citation](#citation)

Official PyTorch implementation of **SAGE**. Simulator-provided physical states guide visual reinforcement learning during training; the deployed policy acts from **images alone**. A jointly trained state teacher guides the visual student's representations, actions, and values, while a scheduled handover increases the student's share of environment interaction.

![SAGE vision-only evaluation in a gapless two-row, six-column grid: DMC Humanoid Run, Walk, Stand and Dog Walk, Stand, Trot above; Meta-World Hand Insert, Soccer, Disassemble and Adroit Pen, Door, Hammer below.](assets/demos/sage-demo.gif)

*Vision-only evaluation on DMC, Meta-World, and Adroit. Looped excerpts from selected episodes; see the [full videos and selection protocol](evaluation/README.md#weights-and-saved-results).*

**Paper:** A public manuscript link and paper citation will be added when available. Software citation metadata is provided in [CITATION.cff](CITATION.cff).

## Method Overview

![SAGE framework: state-assisted representation, action, and value learning; progressive behavior handover; and vision-only deployment.](assets/figures/sage-overview.svg)

*Physical states supervise training. Only the image encoder and visual actor are needed for deployment.*

SAGE learns a state teacher and a visual student concurrently from paired state-image transitions in shared replay:

| Mechanism | Role |
| --- | --- |
| **Representation guidance** | Asymmetric InfoNCE aligns visual latents with detached state latents. Auxiliary reward and latent-transition prediction regularize both branches. |
| **Action distillation** | The visual actor matches action means from an exponential moving average (EMA) state actor. The state actor learns through reinforcement learning. |
| **Value guidance** | The visual critic combines its own temporal-difference objective with Q-value targets from the EMA state critics, helping train the image representation. |
| **Progressive behavior handover** | One actor is selected at each interaction step. A schedule increases student-controlled data collection while retaining teacher supervision on shared replay. |

The visual actor learns through action distillation. Evaluation uses the deterministic image-to-action path in `act(..., eval_mode=True)` without state inputs. See [agents/SAGE.py](agents/SAGE.py), [cfgs/agent/SAGE.yaml](cfgs/agent/SAGE.yaml), and the [method and configuration notes](docs/method.md) for implementation details and schedule conventions.

## Benchmark Results

The supplied learning curves compare SAGE with DreamerV3, TD-MPC2, and TACO on **13 tasks** covering locomotion, robotic arm manipulation, and dexterous hand manipulation. Lines show means over **four training seeds**; shaded regions indicate standard deviations across seeds.

| Benchmark | Tasks | Frames shown in the figures | Available checkpoints |
| --- | --- | --- | ---: |
| DeepMind Control Suite (DMC) | Humanoid Run / Walk / Stand; Dog Walk / Stand / Trot | 10M for Humanoid Run, Humanoid Walk, and Dog Walk; 3M for the other three tasks | 6 |
| Meta-World | Disassemble, Basketball, Soccer, Hand Insert | 2M per task | 4 |
| Adroit | Pen, Door, Hammer | 2M per task | 3 |

### DeepMind Control Suite

![Learning curves for SAGE, DreamerV3, TD-MPC2, and TACO on six DMC tasks.](assets/figures/results-dmc.svg)

*Episodic returns on six DMC tasks.*

### Meta-World

![Success-rate curves for SAGE, DreamerV3, TD-MPC2, and TACO on four Meta-World tasks.](assets/figures/results-metaworld.svg)

*Success rates on Disassemble, Basketball, Soccer, and Hand Insert.*

### Adroit

![Success-rate curves for SAGE, DreamerV3, TD-MPC2, and TACO on three Adroit tasks.](assets/figures/results-adroit.svg)

*Success rates on Pen, Door, and Hammer.*

The [data/](data/README.md) directory releases a **subset of the figure data**, including additional comparisons with state-assisted methods, background distractions, and state-based SAC. The [figure asset guide](assets/figures/README.md) documents the vector panels used above and their assembly. See [reproducibility and artifact scope](docs/reproducibility.md) for the distinction between training curves, configuration budgets, and checkpoint evaluations.

## Evaluate a Checkpoint

[evaluation/](evaluation/README.md) provides **13 exported SAGE checkpoints**, an evaluation entry point using the shared root-level implementation, saved JSON reports, and MP4 videos. They cover all six DMC tasks, all four Meta-World tasks, and all three Adroit tasks above.

After cloning, download the actual weights with Git LFS and verify the artifacts from the repository root:

```bash
git clone https://github.com/Jamekais/SAGE.git
cd SAGE
git lfs install --local
git lfs pull
sha256sum --check SHA256SUMS
```

Prepare the [DMC/Adroit environment](docs/installation.md#1-dmc-and-adroit-environment), then evaluate the default Humanoid Run checkpoint:

```bash
conda activate dmc
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/lib/nvidia"
python evaluation/evaluate.py
```

Edit `BENCHMARK`, `TASK_NAME`, and `DEVICE` at the top of [evaluation/evaluate.py](evaluation/evaluate.py) to select another task. Adroit also requires the [MuJoCo 2.1 setup](docs/installation.md#5-running-adroit-experiments); Meta-World uses the separate `mw` environment.

Saved reports evaluate **individual checkpoints for 20 episodes with environment seed 1000**. They have a different scope from the training curves averaged over four training seeds. The [evaluation guide](evaluation/README.md) lists measured scores, weight formats, preprocessing, success definitions, video selection, and validation commands.

## Train SAGE

Complete the [installation guide](docs/installation.md), then run from the repository root. Select a task from [cfgs/task/](cfgs/task/) and an available GPU:

```bash
# DMC: Python 3.8, Hydra 1.1.0.
conda activate dmc
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/lib/nvidia"
python train.py task=humanoid_walk device=cuda:0 seed=0

# Adroit: the same environment, with MuJoCo 2.1 installed.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia"
python train_adroit.py task=hammer device=cuda:0 seed=0

# Meta-World: separate Python 3.10 environment, Hydra 1.3.2.
conda activate mw
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/lib/nvidia"
python train.py task@_global_=basketball device=cuda:0 seed=0
```

Both scripts automatically resume an existing `snapshot.pt` in the selected output directory. For an independent run, use a new `hydra.run.dir`. The [reproducibility guide](docs/reproducibility.md) describes output files, frame and schedule units, and the scope of previous validation. Fresh environment installation and full benchmark reproduction remain to be validated.

## Repository Guide

| Path | Contents |
| --- | --- |
| [agents/](agents/SAGE.py) | State teacher, visual student, guidance objectives, and action selection |
| [cfgs/](cfgs/) | Agent and task configurations, learning rates, schedules, and training budgets |
| [train.py](train.py), [train_adroit.py](train_adroit.py) | Training entry points for DMC/Meta-World and Adroit |
| [envs/](envs/) | Benchmark wrappers and state/pixel observations |
| [evaluation/](evaluation/README.md) | Exported weights, evaluation entry point, reports, videos, and tests |
| [data/](data/README.md) | Partial release of numerical figure data |
| [assets/figures/](assets/figures/README.md) | Four SVG figures and their source provenance |
| [assets/demos/](assets/demos/README.md) | Homepage evaluation GIF, source clips, and regeneration instructions |
| [docs/](docs/README.md) | Installation, method notes, reproducibility, and publication guidance |
| [scripts/](scripts/) | Optional SVG assembly and evaluation GIF generation |
| [rrl-dependencies/](rrl-dependencies/), [rrl_local/](rrl_local/) | Bundled Adroit dependencies and wrappers |
| [LICENSES/](LICENSES/), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Third-party licenses, attribution, and provenance |

## Citation

If you use SAGE's implementation or released artifacts in your research, please cite this repository using [CITATION.cff](CITATION.cff). The paper citation will be added when the manuscript becomes publicly available.

## License and Acknowledgements

The original SAGE implementation is licensed under the [MIT License](LICENSE), with copyright held by Xiaosong Jing. Bundled dependencies retain their respective licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [LICENSES/](LICENSES/).

We thank the [DrM](https://github.com/XuGW-Kevin/DrM), [DrQ-v2](https://github.com/facebookresearch/drqv2), and [RRL](https://github.com/facebookresearch/RRL) authors for shared utilities and Adroit infrastructure, and the contributors to [mj_envs](https://github.com/vikashplus/mj_envs), [mjrl](https://github.com/aravindr93/mjrl), [Adroit](https://github.com/vikashplus/Adroit), [DeepMind Control Suite](https://github.com/google-deepmind/dm_control), [Meta-World](https://github.com/Farama-Foundation/Metaworld), and [MuJoCo](https://github.com/google-deepmind/mujoco).
