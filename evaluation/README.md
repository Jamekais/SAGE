# SAGE Weight Evaluation and Video Recording

`evaluation/` contains exported SAGE weights, the evaluation entry point, tests, and saved evaluation reports and videos.
Evaluation imports the shared model, environment wrappers, and utilities from the repository root.
Historical export paths use the algorithm's former name, S2VAD.

## Run Evaluation

First prepare the appropriate environment using the [installation guide](../docs/installation.md). The exported `.pt` files are stored with Git LFS; after cloning, run `git lfs pull` from the repository root to download the actual weights. See the [artifact download instructions](../docs/publishing.md#download-and-verify-artifacts) for details.

Starting from the repository root, run:

```bash
cd evaluation
python evaluate.py
```

You can also run `python evaluation/evaluate.py` from the repository root; weight and result paths do not depend on the current working directory.
Keep `evaluation/` inside the repository: its entry points automatically add the repository root to the Python import path.
No command-line arguments are required: edit the variables at the top of `evaluate.py`.
The current default evaluates DMC `humanoid_run` for 20 complete episodes with environment seed 1000 and saves a video.

| Benchmark | Conda environment | Settings before running |
| --- | --- | --- |
| DMC | `dmc` | `LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/lib/nvidia"` |
| Adroit | `dmc` | `LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia"` |
| Meta-World | `mw` | `LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/lib/nvidia"` |

Environment names match the installation guide. Run the default humanoid run evaluation from the repository root as follows:

```bash
conda activate dmc
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/lib/nvidia"
python evaluation/evaluate.py
```

Adroit additionally requires MuJoCo 2.1 and the bundled root-level `rrl-dependencies/` and `rrl_local/` directories.
The shared adapter prioritizes the `mj_envs` and `mjrl` sources bundled at the repository root.
If MuJoCo is installed elsewhere, adjust the library path in the table.
Reset the library path when switching back to DMC or Meta-World so that MuJoCo 2.1 libraries do not remain active.

Use the root-level [requirements-dmc.txt](../requirements-dmc.txt) for DMC/Adroit and [requirements-mw.txt](../requirements-mw.txt) for Meta-World; follow the installation guide for the local Adroit packages.
Install the two sets of dependencies in separate environments.
Video recording also requires an `ffmpeg` executable with `libx264` support in the system PATH.

## Evaluation Settings

```python
BENCHMARK = 'dmc'
TASK_NAME = 'humanoid_run'
WEIGHTS_PATH = PROJECT_ROOT / 'weights' / BENCHMARK / (normalize_task(BENCHMARK, TASK_NAME) + '.pt')
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
NUM_EPISODES = 20
ENV_SEED = 1000
IMAGE_SIZE = 84
SAVE_VIDEO = True
VIDEO_FPS = 25
VIDEO_SIZE = 300
```

- `BENCHMARK`, `TASK_NAME`: Select a task with available weights from the table below. The default weight path is computed from these values.
- `WEIGHTS_PATH`: Optionally select other weights. Relative paths are resolved against `evaluation/`.
- `DEVICE`: Set the policy inference device, such as `'cuda:2'` or `'cpu'`. Offscreen rendering still requires a compatible graphics runtime.
- `NUM_EPISODES`: Number of complete evaluation episodes; use a positive integer.
- `ENV_SEED`: Set once when creating the environment to reproduce the sequence of initial scenes. Subsequent episodes advance the random sequence. Set to `None` to leave the seed unset.
- `IMAGE_SIZE`: Side length of model input images; all bundled weights use 84.
- `SAVE_VIDEO`: Save an MP4 of the selected episode; enabled by default.
- `VIDEO_FPS`: A positive, finite frame rate; defaults to 25.
- `VIDEO_SIZE`: Side length of separately rendered video frames. Use an even integer of at least 2; defaults to 300. This does not change model inputs.

The entry point reads network dimensions and the frame-stack size from the weights, strictly loads the complete `SAGEAgent` in [../agents/SAGE.py](../agents/SAGE.py), freezes its parameters, and calls `act(..., eval_mode=True)` without training updates.
Training and evaluation share [../utils.py](../utils.py) and the wrappers in [../envs/](../envs/); [../envs/evaluation.py](../envs/evaluation.py) adapts their time steps to the evaluation loop.

## Weights and Saved Results

The 13 bundled `.pt` files contain exported model weight dictionaries, each with 13 networks and 167 CPU tensors.
They do not include optimizer states or the complete training configuration.
The loader supports both legacy top-level names (`SAT`, `OAT`) and the current SAGE names.
All networks are loaded with `strict=True`; missing, unexpected, or duplicate networks and incompatible tensors are rejected.

The following values come from the saved JSON reports. All reports use environment seed 1000 and 20 episodes.
These are evaluations of the bundled checkpoints; they do not replace the paper's training curves or aggregate results across training seeds.

| Benchmark | Task / weight file | Mean return | Success rate |
| --- | --- | ---: | ---: |
| DMC | `weights/dmc/humanoid_run.pt` | 374.883 | — |
| DMC | `weights/dmc/humanoid_stand.pt` | 847.316 | — |
| DMC | `weights/dmc/humanoid_walk.pt` | 823.870 | — |
| DMC | `weights/dmc/dog_stand.pt` | 832.370 | — |
| DMC | `weights/dmc/dog_trot.pt` | 700.723 | — |
| DMC | `weights/dmc/dog_walk.pt` | 703.831 | — |
| Adroit | `weights/adroit/hammer.pt` | 788.801 | 90% |
| Adroit | `weights/adroit/pen.pt` | 168.632 | 80% |
| Adroit | `weights/adroit/door.pt` | 167.070 | 95% |
| Meta-World | `weights/metaworld/basketball.pt` | 4023.142 | 95% |
| Meta-World | `weights/metaworld/hand-insert.pt` | 2278.117 | 75% |
| Meta-World | `weights/metaworld/soccer.pt` | 1347.404 | 65% |
| Meta-World | `weights/metaworld/disassemble.pt` | 4378.357 | 100% |

Supported task aliases include DMC's `humanoidstand`, `humanoidwalk`, `dogstand`, `dogtrot`, and `dogwalk`; Meta-World's `handinsert`, `hand_insert`, and task names with a `-v3` suffix; and Adroit's `*-v0` names.
Reports and exported weights use canonical task names. Weights are available for all four integrated Meta-World tasks.

<details>
<summary>Export provenance and selected checkpoint diagnostics</summary>

The environment names `drm` and `newMW` below identify the original local export environments; the installation guide names the corresponding environments `dmc` and `mw`.

The humanoid run weights were exported from `exp_local/S2VAD_humanoid_run_1/snapshot.pt` in the `drm` environment.
All 13 networks and 167 CPU tensors were compared individually with the original checkpoint and passed strict SAGE loading.
The model uses 84×84 images, a stack of 3 frames, a 67-dimensional training state, 21-dimensional actions, and 50-dimensional features.
The recorded evaluation in `drm` used 20 episodes with environment seed 1000; each episode completed 500 decision steps.
The mean return was 374.883, with a standard deviation of 19.178.
The video shows episode 16, which had the highest return of 397.118.
The report and video are saved at `results/dmc/humanoid_run.json` and `results/dmc/humanoid_run.mp4`.

The humanoid walk weights were exported from `exp_local/S2VAD_humanoid_walk_0/snapshot.pt` in the `drm` environment.
All 13 networks and 167 tensors were previously compared individually with the original checkpoint and passed strict SAGE loading.
The model uses 84×84 images, a stack of 3 frames, a 67-dimensional training state, 21-dimensional actions, and 50-dimensional features.
The recorded evaluation in `drm` used 20 episodes with environment seed 1000; each episode completed 500 decision steps.
The mean return was 823.870, with a standard deviation of 192.499.
Episode 20 returned 2.184 and is included in these statistics; the remaining 19 episodes had a mean return of 867.117.
The video shows episode 3, which had the highest return of 899.696.
The report and video are saved at `results/dmc/humanoid_walk.json` and `results/dmc/humanoid_walk.mp4`.

The soccer weights were previously exported from `exp_local/S2VAD_soccer_0/snapshot.pt` in the `newMW` environment.
All 13 networks and 167 tensors were previously compared individually with the original checkpoint and passed strict SAGE loading.
The model uses 84×84 images, a stack of 3 frames, a 78-dimensional training state, 4-dimensional actions, and 50-dimensional features.
All 20 soccer episodes completed 250 decision steps; 13 succeeded, and the return standard deviation was 992.008.
The report and video of the first successful episode are saved at `results/metaworld/soccer.json` and `results/metaworld/soccer.mp4`.

The disassemble weights were previously exported from `exp_local/S2VAD_disassemble_2/snapshot.pt` in the `newMW` environment.
All 13 networks and 167 tensors were previously compared individually with the original checkpoint and passed strict SAGE loading.
The model uses 84×84 images, a stack of 3 frames, an 81-dimensional training state, 4-dimensional actions, and 50-dimensional features.
The recorded evaluation in `newMW` used 20 episodes with environment seed 1000; all episodes completed 250 decision steps and succeeded.
The mean return was 4378.357, with a standard deviation of 151.430.
The report and video of the first successful episode are saved at `results/metaworld/disassemble.json` and `results/metaworld/disassemble.mp4`.

</details>

Each complete evaluation overwrites `results/<benchmark>/<task>.json`, recording per-episode returns, step counts, success flags, summary statistics, the seed, and the weight path.
For files inside the project, `weights` and `video.path` are relative to `evaluation/` and remain valid if the whole repository is moved.
Custom weights outside the directory retain absolute paths.
Resolve relative paths as `Path(evaluation_directory) / report['weights']`, and use the same rule for video paths.
The console displays the actual output locations.

Videos are saved as `<task>.mp4` alongside the reports.
DMC selects the episode with the highest cumulative return, choosing the earliest episode in a tie.
Meta-World and Adroit select the first successful episode.
If all episodes fail, the previous video for that task is removed and the report records `video: null`.
When recording is disabled, the report omits the `video` field and existing MP4 files are retained.
Videos use H.264 and include the initial frame after reset and a frame after each decision step until the episode ends.
Frames are rendered separately at the same simulator state, without rerunning the episode or changing the policy observation size, camera, or preprocessing.

The project README displays a [twelve-task animated overview](../assets/demos/README.md) derived from these saved videos. Its source selection, temporal excerpts, looping, and regeneration command are documented separately. The first two DMC panels show Humanoid Run and Humanoid Walk, respectively.

## Environment and Evaluation Rules

- DMC: RGB images, repeated initial-frame stacking, action repeat of 2, and 500 decision steps per episode by default. Uses the training camera and EGL by default; `MUJOCO_GL` can select another available backend.
- Meta-World: The `corner2` camera at `[0.75, 0.075, 0.7]`, with zero-filled history before the first frame. Rewards from two underlying action steps are summed, with at most 250 decision steps; an underlying early termination ends the episode immediately. Success at any step marks the episode as successful, but success alone does not end it. Video recording uses a separate renderer and restores the observation's OpenGL context.
- Adroit: The `top` camera for hammer and door, and `vil_camera` for pen. Preserves the original RGB orientation, repeats the initial frame three times, uses action repeat of 2, and scales cumulative returns by 1/20. Hammer and door allow at most 100 decision steps; pen allows 50. Success requires a cumulative underlying `goal_achieved` count strictly greater than 25 for hammer and door, or 20 for pen.

## Validation and Extensions

In the DMC/Adroit environment with the Adroit dynamic libraries configured, run from this directory:

```bash
python -m unittest discover -s tests -v
```

The tests cover strict loading and tensor comparisons for all available weights, legacy and current weight names, shared encoders, rejection of invalid weights, evaluation statistics, environment adapters, and MP4 encoding.

To add a benchmark, register its shared training module in [../envs/__init__.py](../envs/__init__.py) and connect its factory in `make_environment`.
The wrapper must expose `observation_spec()`, `action_spec()`, `reset()`, `step(action)`, and `close()` for [EvaluationEnvironment](../envs/evaluation.py).
For video recording, also implement `render_video(width, height)` while preserving the training preprocessing and reward definitions.
