# Third-party notices

The original SAGE contributions are licensed under the MIT License in [LICENSE](LICENSE), with copyright held by Xiaosong Jing. The components listed below carry their upstream copyright notices and license terms.

## DrM

The SAGE author obtained `rrl-dependencies/` and `rrl_local/` from the DrM repository. DrM distributes its original contributions under the MIT License, with the copyright notice `Copyright (c) 2024 DrM authors`. A complete copy is provided in [LICENSES/DrM-MIT.txt](LICENSES/DrM-MIT.txt).

The source repository and reviewed license are linked below.

- [DrM repository](https://github.com/XuGW-Kevin/DrM)
- [DrM license at the reviewed revision](https://github.com/XuGW-Kevin/DrM/blob/989732d68d3eed986ddfc9809909a3c3171ca049/LICENSE)

Shared implementations in `utils.py` include `LinearOutputHook`, `cal_dormant_ratio`, `perturb`, `set_seed_everywhere`, `Until`, `Every`, `Timer`, `TruncatedNormal`, `to_torch`, and `weight_init`. Shared support code also includes `AverageMeter` in `logger.py` and `_worker_init_fn` in `replay_buffer.py`. The source headers identify the applicable upstream MIT notice.

Evaluation imports the shared root-level `utils.py`, including `to_torch`, `weight_init`, `Timer`, and `TruncatedNormal`; the same DrM and DrQ-v2 MIT license copies apply.

## DrQ-v2

DrM acknowledges DrQ-v2 as an upstream codebase. The SAGE utility implementations of `set_seed_everywhere`, `Until`, `Every`, `Timer`, `TruncatedNormal`, `to_torch`, and `weight_init` also match the reviewed DrQ-v2 implementations. The upstream copyright notice is `Copyright (c) Facebook, Inc. and its affiliates.` A complete copy of its MIT License is provided in [LICENSES/DrQv2-MIT.txt](LICENSES/DrQv2-MIT.txt).

- [DrQ-v2 repository](https://github.com/facebookresearch/drqv2)
- [DrQ-v2 license](https://github.com/facebookresearch/drqv2/blob/main/LICENSE)

## Bundled Adroit dependencies and wrappers

The direct distribution source for these directories is DrM. The table records their original projects and the license texts included with SAGE. The Apache-2.0 terms apply to the inherited RRL code in `rrl_local/`, together with the MIT notice for DrM contributions. Original copyright headers in the wrapper files identify Rutav Shah and Facebook, Inc. and its affiliates.

| Local path | Original project | License text distributed with SAGE |
|---|---|---|
| `rrl-dependencies/` | [RRL](https://github.com/facebookresearch/RRL) | [Apache-2.0](rrl-dependencies/LICENSE) |
| `rrl-dependencies/mj_envs/` | [mj_envs](https://github.com/vikashplus/mj_envs) | [Apache-2.0](rrl-dependencies/mj_envs/LICENSE) |
| `rrl-dependencies/mjrl/` | [mjrl](https://github.com/aravindr93/mjrl) | [Apache-2.0](rrl-dependencies/mjrl/LICENSE) |
| `rrl-dependencies/mj_envs/dependencies/Adroit/` | [Adroit](https://github.com/vikashplus/Adroit) | [Apache-2.0](rrl-dependencies/mj_envs/dependencies/Adroit/LICENSE) |
| `rrl_local/` | RRL wrappers distributed through DrM | [RRL Apache-2.0](rrl-dependencies/LICENSE) and [DrM MIT](LICENSES/DrM-MIT.txt) |

Upstream copyright notices, license texts, and component documentation accompany the bundled dependencies.

## Local adaptations

`rrl_local/rrl_multicam.py`, shared by training and evaluation, adapts `BasicAdroitEnv.get_env_state` to call the underlying environment's `get_env_state()` method without an extra argument. Its source header records this local modification. The local wrappers omit the unused Franka adapter and obsolete commented implementations. Upstream example runs and demonstration artifacts are excluded from this distribution. Attribution headers have also been added to the shared utilities identified above.

## Provenance record

| Record | Value |
|---|---|
| Direct source of the bundled Adroit directories | DrM |
| Original copy date | Unrecorded |
| Original copied DrM revision | Unrecorded |
| License and source comparison date | 2026-11-26 |
| DrM revision used for the comparison | `989732d68d3eed986ddfc9809909a3c3171ca049` |

The SAGE author's source information establishes the copy provenance. The review reference records the revision used to check the upstream license and shared implementations.

## Benchmark runtimes and simulator distribution

The benchmark runtimes are installed as external dependencies according to [README.md](README.md). Their distributions carry their respective license terms.

- [DeepMind Control Suite](https://github.com/google-deepmind/dm_control)
- [Meta-World](https://github.com/Farama-Foundation/Metaworld)
- [MuJoCo](https://github.com/google-deepmind/mujoco)

The bundled `mujoco210-linux-x86_64.tar.gz` archive contains the MuJoCo 2.1 binary distribution. MuJoCo 2.1.0 is distributed under Apache-2.0, as stated in the [upstream README at tag 2.1.0](https://github.com/google-deepmind/mujoco/blob/2.1.0/README.md), with the copyright notice `Copyright 2021 DeepMind Technologies Limited`. A complete, unmodified copy of the [upstream license at tag 2.1.0](https://github.com/google-deepmind/mujoco/blob/2.1.0/LICENSE) is included in [LICENSES/MuJoCo-2.1.0-Apache-2.0.txt](LICENSES/MuJoCo-2.1.0-Apache-2.0.txt).

The archive also contains embedded third-party notices in `mujoco210/THIRD_PARTY_NOTICES`. Those notices remain inside the distributed archive. Its upstream release information is available from the [MuJoCo 2.1.0 release](https://github.com/google-deepmind/mujoco/releases/tag/2.1.0).
