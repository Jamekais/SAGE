# Evaluation and Video Recording

To make the experimental results easier to verify, we extracted and saved the model weights from SAGE's final training checkpoints on all 13 tasks. These weights can be used to evaluate the policies in the corresponding environments and record videos.

## Run

Prepare the environments using the [installation guide](../docs/installation.md). Video recording requires `ffmpeg` with `libx264` support.

Edit the settings at the top of [evaluate.py](evaluate.py):

```python
BENCHMARK = 'dmc'          # 'dmc', 'adroit', or 'metaworld'
TASK_NAME = 'humanoid_run'
NUM_EPISODES = 20
SAVE_VIDEO = True
```

Available tasks are the weight filenames in [weights/](weights/), without the `.pt` extension. The matching weights are selected automatically.

Run from the repository root (DMC example):

```bash
git lfs pull
conda activate dmc
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/lib/nvidia"
python evaluation/evaluate.py
```

For Meta-World, activate `mw` instead. For Adroit, use `dmc` and set `LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia"` before running.

Reports and recorded videos are saved as `results/<benchmark>/<task>.json` and `.mp4` under [evaluation/](.).
