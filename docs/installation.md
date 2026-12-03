# Installation

[Project overview](../README.md) · [Reproducibility](reproducibility.md) · [Checkpoint evaluation](../evaluation/README.md)

Run shell commands from the repository root unless a command explicitly changes directories.

Use two Conda environments to accommodate the benchmarks' dependency versions.

- `dmc`: for DMC and Adroit experiments
- `mw`: for Meta-World experiments

The version tables below record the working runtime environments used for validation. They are a starting point for reproducing the experiments; a complete installation in fresh Conda environments has not yet been validated. Changing MuJoCo, Gym, Gymnasium, NumPy, Hydra, or Meta-World versions may affect compatibility.

> The following instructions assume a Linux system with an NVIDIA GPU and CUDA 11.8-compatible drivers.

---

## 1. DMC and Adroit Environment

### 1.1 Create the Conda Environment

Create and activate a Python 3.8 environment:

```bash
conda create -n dmc python=3.8
conda activate dmc
```

### 1.2 Install Dependencies

From the repository root, install the pinned packages:

```bash
python -m pip install -r requirements-dmc.txt
```

[requirements-dmc.txt](../requirements-dmc.txt) contains the packages listed below, with versions verified against the working DMC/Adroit environment. It also configures the official CUDA 11.8 PyTorch package index, so a separate PyTorch installation command is not needed. Pip installs the packages' transitive dependencies automatically; this file does not pin every transitive dependency. For Adroit, also complete [Section 1.3](#13-install-local-dependencies) and the [MuJoCo 2.1 setup](#5-running-adroit-experiments).

<details>
<summary>Verified package versions for DMC and Adroit</summary>

| Package | Version |
|---|---:|
| `absl-py` | `0.13.0` |
| `Cython` | `0.29.37` |
| `dm-control` | `1.0.8` |
| `dm-env` | `1.6` |
| `dm-tree` | `0.1.8` |
| `gym` | `0.23.0` |
| `gym-notices` | `0.1.0` |
| `gymnasium` | `1.1.1` |
| `hydra-core` | `1.1.0` |
| `hydra-submitit-launcher` | `1.1.5` |
| `imageio` | `2.9.0` |
| `imageio-ffmpeg` | `0.4.4` |
| `matplotlib` | `3.4.2` |
| `mujoco` | `2.3.0` |
| `mujoco-py` | `2.1.2.14` |
| `tqdm` | `4.67.3` |
| `torch` | `2.1.0+cu118` |
| `torchaudio` | `2.1.0+cu118` |
| `torchrl` | `0.1.1` |
| `torchvision` | `0.16.0+cu118` |
| `termcolor` | `1.1.0` |
| `tensorboard` | `2.10.0` |
| `setuptools` | `60.0.0` |
| `opencv-python` | `4.5.3.56` |
| `numpy` | `1.23.5` |

</details>

### 1.3 Install Local Dependencies

For Adroit experiments, install the bundled dependencies in editable mode from the repository root.

```bash
cd rrl-dependencies
pip install -e .

cd mj_envs
pip install -e .

cd ../mjrl
pip install -e .

cd ../..
```

---

## 2. GPU and Rendering Requirements

The training code already sets the following environment variables:

```python
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MUJOCO_GL"] = "egl"
```

Because MuJoCo uses EGL rendering, the experiments require an available NVIDIA GPU. The program cannot run on a machine without a compatible GPU and NVIDIA driver.

Select an available GPU with the `device` setting in `cfgs/config.yaml` or a command-line override such as `device=cuda:0`.

```bash
nvidia-smi
```

If jobs are launched through a workload manager such as Slurm, make sure that the job requests a GPU and that the configured GPU index is valid inside the allocated job.

---

## 3. Select a Benchmark and Task

Activate the Conda environment for the benchmark and select a task from `cfgs/task/`. Use `task=<task>` with Hydra 1.1.0 in the DMC/Adroit environment, and `task@_global_=<task>` with Hydra 1.3.2 in the Meta-World environment. The training script imports the corresponding environment module when it sets up the experiment.

| Benchmark | Conda environment | Training script | Example task |
|---|---|---|---|
| DMC | `dmc` | `train.py` | `cheetah_run` |
| Adroit | `dmc` | `train_adroit.py` | `hammer` |
| Meta-World | `mw` | `train.py` | `basketball` |

The default task in `cfgs/config.yaml` is `hammer`. Pass a DMC or Meta-World task explicitly when using `train.py`.

---

## 4. Running DMC Experiments

Before running DMC, activate the DMC configuration described in [Section 5.3](#53-add-environment-switching-functions):

```bash
use_dmc
```

Alternatively, if the shell helper functions have not been configured, activate the environment and set the library path manually:

```bash
conda activate dmc
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/lib/nvidia"
```

Start the DMC experiment from the repository root.

```bash
python train.py task=cheetah_run device=cuda:0
```

---

## 5. Running Adroit Experiments

Adroit uses the same `dmc` Conda environment but additionally requires MuJoCo 2.1.

### 5.1 Extract MuJoCo 2.1

The following archive is included in the repository root. Run the extraction command from that directory:

```text
mujoco210-linux-x86_64.tar.gz
```

Extract it under `$HOME/.mujoco`:

```bash
mkdir -p "$HOME/.mujoco"
tar -xzf mujoco210-linux-x86_64.tar.gz -C "$HOME/.mujoco"
```

After extraction, confirm that the following directory exists:

```text
$HOME/.mujoco/mujoco210/bin
```

If MuJoCo was extracted elsewhere, use its actual installation path in the configuration below.

### 5.2 Understand the Library Path Conflict

Adroit requires the native libraries in the MuJoCo 2.1 `bin` directory to be included in `LD_LIBRARY_PATH`. However, leaving this directory in `LD_LIBRARY_PATH` when switching back to DMC can cause MuJoCo library conflicts and runtime errors.

Therefore, do not permanently export an Adroit-specific `LD_LIBRARY_PATH` as a global setting in `~/.bashrc`. Instead, use separate shell functions for Adroit and DMC.

If an Adroit-specific line similar to the following is already present in `~/.bashrc`, remove it or comment it out:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

### 5.3 Add Environment-Switching Functions

Add the following configuration to `~/.bashrc`:

```bash
# Directory containing the extracted MuJoCo 2.1 installation.
export MUJOCO210_HOME="$HOME/.mujoco/mujoco210"

use_adroit() {
    conda activate dmc
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$MUJOCO210_HOME/bin:/usr/lib/nvidia"
}

use_dmc() {
    conda activate dmc
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/lib/nvidia"
}
```

If MuJoCo 2.1 was extracted to a different location, change `MUJOCO210_HOME`. For example:

```bash
export MUJOCO210_HOME="/absolute/path/to/mujoco210"
```

`MUJOCO210_HOME` must point directly to the extracted `mujoco210` directory, which contains the `bin` subdirectory.

Reload the shell configuration after adding the functions:

```bash
source ~/.bashrc
```

Use the appropriate function before each experiment:

```bash
use_adroit
```

or:

```bash
use_dmc
```

These functions intentionally replace `LD_LIBRARY_PATH` instead of appending to its previous value. This prevents the MuJoCo 2.1 libraries required by Adroit from remaining active when switching back to DMC.

### 5.4 Start Adroit Training

Activate the Adroit configuration:

```bash
use_adroit
```

Start the Adroit experiment from the repository root.

```bash
python train_adroit.py task=hammer device=cuda:0
```

---

## 6. Meta-World Environment

Meta-World requires a separate Python 3.10 environment because its MuJoCo and package requirements are incompatible with the DMC/Adroit environment.

### 6.1 Create the Conda Environment

```bash
conda create -n mw python=3.10
conda activate mw
```

### 6.2 Install Dependencies

From the repository root, install the pinned packages in the separate Python 3.10 environment:

```bash
python -m pip install -r requirements-mw.txt
```

[requirements-mw.txt](../requirements-mw.txt) contains the packages listed below, with versions verified against the working Meta-World environment. It also configures the official CUDA 11.8 PyTorch package index. Pip installs transitive dependencies automatically. Do not install both requirements files into the same environment.

The following versions were recorded from the working Python 3.10 environment. Packages such as `gym` and `dm-control` were present in that environment but are not imported by the Meta-World training path.

<details>
<summary>Verified package versions for Meta-World</summary>

| Package | Version |
|---|---:|
| `absl-py` | `2.4.0` |
| `dm-control` | `1.0.17` |
| `dm-env` | `1.6` |
| `dm-tree` | `0.1.10` |
| `gym` | `0.26.2` |
| `gym-notices` | `0.1.0` |
| `gymnasium` | `1.1.1` |
| `hydra-core` | `1.3.2` |
| `hydra-submitit-launcher` | `1.2.0` |
| `imageio` | `2.37.3` |
| `matplotlib` | `3.10.9` |
| `mujoco` | `3.3.0` |
| `metaworld` | `3.0.0` |
| `numpy` | `1.23.5` |
| `opencv-python` | `4.11.0.86` |
| `tensorboard` | `2.20.0` |
| `termcolor` | `3.3.0` |
| `torch` | `2.1.1+cu118` |
| `torchvision` | `0.16.1+cu118` |
| `tqdm` | `4.67.3` |

</details>

A short training run was validated in the existing environment. The published Meta-World 3.0.0 package was also checked for reset, rendering, one environment step, and state dimensions on all four configured Meta-World tasks. These checks do not establish that a fresh installation of the full environment is reproducible. Gymnasium emitted observation-space warnings for the underlying Meta-World observations during these checks; the runs completed, and the extracted SAGE state vectors passed their shape and finite-value checks.

### 6.3 Run Meta-World Experiments

Activate the Meta-World environment and start training from the repository root.

```bash
conda activate mw
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:/usr/lib/nvidia"
python train.py task@_global_=basketball device=cuda:0
```

---

## 7. CUDA Compatibility

The provided PyTorch wheels were built for CUDA 11.8. A separate system-wide CUDA 11.8 toolkit is not always required, but the installed NVIDIA driver must support CUDA 11.8.

Check the driver and GPU availability with:

```bash
nvidia-smi
```
