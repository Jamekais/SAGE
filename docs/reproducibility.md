# Reproducibility and Artifact Scope

[Project overview](../README.md) · [Installation](installation.md) · [Checkpoint evaluation](../evaluation/README.md)

## Training Runs

Keep the dependency versions fixed when comparing experimental results. In particular, changes to MuJoCo, Gym, Gymnasium, NumPy, Hydra, or Meta-World may break API compatibility.

Training outputs are written to `exp_local/<method>_<task_name>_<seed>/`, including Hydra configuration files, CSV metrics, replay episodes, and `snapshot.pt` when snapshots are enabled. Both training scripts automatically load an existing `snapshot.pt` from the selected output directory. For an independent run, select a new directory with `hydra.run.dir=/path/to/new/run`; setting `save_snapshot=false` alone does not disable loading an existing snapshot.

## Frames, Decisions, and Schedules

The training scripts define `global_frame = global_step * action_repeat`. With the default `action_repeat=2`, one policy decision corresponds to two environment frames. Frame-based training and evaluation intervals use this conversion; the agent's exploration and guidance schedules receive `global_step`, measured in policy decisions. See the [schedule conventions](method.md#schedule-conventions) before changing these settings.

The README's benchmark table reports the horizons displayed in the supplied figures. The current task configurations run slightly longer: `hard.yaml` specifies 10.1M frames, `medium.yaml` 3.1M, and `adroit.yaml` and `metaworld.yaml` 2.1M. These configuration budgets and the displayed curve horizons are distinct.

## Released Evidence

| Artifact | Scope |
| --- | --- |
| [Benchmark SVGs](../assets/figures/README.md) | Author-supplied learning curves over four training seeds; lines and shading show mean and standard deviation |
| [Figure data](../data/README.md) | Six JSON files covering a subset of the experiments; curves do not encode seed identities, resolved training configurations, or plotting settings |
| [Exported weights](../evaluation/README.md#weights-and-saved-results) | Thirteen individual policies, with model tensors but no optimizer states or complete training configurations |
| [Evaluation reports and videos](../evaluation/results/) | Twenty episodes per checkpoint with environment seed 1000; videos are selected episodes, as documented in the evaluation guide |
| [Homepage evaluation GIF](../assets/demos/README.md) | Looped excerpts from twelve selected episode videos in an unlabeled two-row, six-column grid, with recorded source hashes; visual demonstration of individual policies |

The vector figures are assembled from supplied PDF panels, rather than replotted from the JSON files. Their assembly script preserves the existing curves, axes, and legends. Smoothing and aggregation settings for the original plots are not encoded in the JSON release. The released artifacts therefore support inspection and checkpoint evaluation, while full figure reproduction also requires the original plotting procedure and experiment metadata.

## Validation Status

Previous checks used existing environments and short training runs with reduced batch sizes. The published Meta-World 3.0.0 package was checked for reset, rendering, one environment step, and finite state vectors with the expected dimensions on all four configured tasks. The [evaluation guide](../evaluation/README.md#validation-and-extensions) describes the available automated checks.

A complete installation in fresh `dmc` and `mw` environments, full benchmark training, and bitwise reproducibility have not been validated. For a reproducible experiment record, retain the resolved Hydra configuration, seed, dependency versions, hardware and driver information, and evaluation protocol alongside each run. Record complete resolved dependencies after validating a fresh installation.
