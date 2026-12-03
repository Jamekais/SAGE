"""Train and evaluate an agent on DMC or Meta-World."""

import os
import warnings
from pathlib import Path

# Set runtime options before importing numerical or rendering libraries.
# ruff: noqa: E402
warnings.filterwarnings("ignore", category=DeprecationWarning)
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MUJOCO_GL"] = "egl"

import hydra
import numpy as np
import torch
from dm_env import specs

import utils
from envs import get_benchmark_name
from logger import Logger
from replay_buffer import ReplayBufferStorage, make_replay_loader

torch.backends.cudnn.benchmark = True


def make_agent(obs_spec, state_spec, action_spec, cfg):
    cfg.obs_shape = obs_spec.shape
    cfg.state_shape = state_spec.shape
    cfg.action_shape = action_spec.shape
    return hydra.utils.instantiate(cfg)


class Workspace:
    """Own the environments, replay data, and training state for one run."""

    def __init__(self, cfg):
        self.work_dir = Path.cwd()
        print(f"workspace: {self.work_dir}")

        self.cfg = cfg
        self.benchmark = get_benchmark_name(cfg)
        print(f"seed: {cfg.seed}")
        self.device = torch.device(cfg.device)
        self.setup()
        state_spec = self.train_env.state_spec()

        self.agent = make_agent(
            self.train_env.observation_spec(),
            state_spec,
            self.train_env.action_spec(),
            self.cfg.agent,
        )

        self.timer = utils.Timer()
        self._global_step = 0
        self._global_episode = 0

    def setup(self):
        self.logger = Logger(self.work_dir)
        print(f"image_width: {self.cfg.image_width}")

        env_kwargs = dict(
            name=self.cfg.task_name,
            frame_stack=self.cfg.frame_stack,
            action_repeat=self.cfg.action_repeat,
            seed=self.cfg.seed,
            image_width=self.cfg.image_width,
        )
        # Import only the benchmark selected by the task configuration.
        if self.benchmark == "dmc":
            from envs import dmc as benchmark

            env_kwargs["noise"] = self.cfg.noise
        elif self.benchmark == "mw":
            from envs import mw as benchmark
        else:
            raise ValueError(
                f"train.py expects a DMC or Meta-World task, got {self.benchmark!r}. "
                "Use train_adroit.py for Adroit tasks."
            )

        utils.set_seed_everywhere(self.cfg.seed)
        self.train_env = benchmark.make(**env_kwargs)
        self.eval_env = benchmark.make(**env_kwargs)

        # create replay buffer
        data_specs = (
            self.train_env.observation_spec(),
            self.train_env.state_spec(),
            self.train_env.action_spec(),
            specs.Array((1,), np.float32, "reward"),
            specs.Array((1,), np.bool_, "success"),
        )

        self.replay_storage = ReplayBufferStorage(data_specs, self.work_dir / "buffer")

        self.replay_buffer, self.replay_loader = make_replay_loader(
            self.work_dir / "buffer",
            self.cfg.replay_buffer_size,
            self.cfg.batch_size,
            self.cfg.replay_buffer_num_workers,
            self.cfg.save_snapshot,
            self.cfg.multistep,
            self.cfg.discount,
        )
        self._replay_iter = None

        print(f"state_dim: {self.train_env.state_spec().shape[0]}")
        print(f"replay_buffer_size: {self.cfg.replay_buffer_size}")
        print(f"batch_size: {self.cfg.batch_size}")

    @property
    def global_step(self):
        return self._global_step

    @property
    def global_episode(self):
        return self._global_episode

    @property
    def global_frame(self):
        return self.global_step * self.cfg.action_repeat

    @property
    def replay_iter(self):
        if self._replay_iter is None:
            self._replay_iter = iter(self.replay_loader)
        return self._replay_iter

    def dmc_eval(self):
        total_steps, episodes_completed, total_reward = 0, 0, 0
        eval_until_episode = utils.Until(self.cfg.num_eval_episodes)
        while eval_until_episode(episodes_completed):
            time_step = self.eval_env.reset()
            is_first_step = True
            while not time_step.last():
                with torch.no_grad(), utils.EvalMode(self.agent):
                    action = self.agent.act(
                        time_step.observation,
                        time_step.state,
                        self.global_step,
                        t0=is_first_step,
                        eval_mode=True,
                    )
                time_step = self.eval_env.step(action)
                is_first_step = False
                total_reward += time_step.reward
                total_steps += 1
            episodes_completed += 1
        with self.logger.log_and_dump_ctx(self.global_frame, phase="eval") as log:
            log("episode_reward", total_reward / episodes_completed)
            log(
                "episode_length",
                total_steps * self.cfg.action_repeat / episodes_completed,
            )
            log("episode", self.global_episode)
            log("step", self.global_step)
            log("success_rate", 1.0)

    def mw_eval(self):
        total_steps, episodes_completed, total_reward, successful_episodes = 0, 0, 0, 0
        eval_until_episode = utils.Until(self.cfg.num_eval_episodes)
        while eval_until_episode(episodes_completed):
            episode_success = False
            time_step = self.eval_env.reset()
            is_first_step = True
            while not time_step.last():
                with torch.no_grad(), utils.EvalMode(self.agent):
                    action = self.agent.act(
                        time_step.observation,
                        time_step.state,
                        self.global_step,
                        t0=is_first_step,
                        eval_mode=True,
                    )
                time_step = self.eval_env.step(action)
                is_first_step = False
                episode_success = episode_success or time_step.success
                total_reward += time_step.reward
                total_steps += 1
            successful_episodes += int(episode_success)
            episodes_completed += 1
        with self.logger.log_and_dump_ctx(self.global_frame, phase="eval") as log:
            log("success_rate", successful_episodes / episodes_completed)
            log("episode_reward", total_reward / episodes_completed)
            log(
                "episode_length",
                total_steps * self.cfg.action_repeat / episodes_completed,
            )
            log("episode", self.global_episode)
            log("step", self.global_step)

    def train(self):
        # predicates
        train_until_step = utils.Until(
            self.cfg.num_train_frames, self.cfg.action_repeat
        )
        seed_until_step = utils.Until(self.cfg.num_seed_frames, self.cfg.action_repeat)
        eval_every_step = utils.Every(
            self.cfg.eval_every_frames, self.cfg.action_repeat
        )
        episode_step, episode_reward, is_first_step = 0, 0, True
        time_step = self.train_env.reset()
        self.replay_storage.add(time_step)

        metrics = None
        while train_until_step(self.global_step):
            if time_step.last():
                self._global_episode += 1
                if metrics is not None:
                    # log stats
                    _, total_time = self.timer.reset()
                    episode_frame = episode_step * self.cfg.action_repeat
                    with self.logger.log_and_dump_ctx(
                        self.global_frame, phase="train"
                    ) as log:
                        log("total_time", total_time)
                        log("episode_reward", episode_reward)
                        log("episode_length", episode_frame)
                        log("episode", self.global_episode)
                        log("step", self.global_step)
                # reset env
                time_step = self.train_env.reset()
                is_first_step = True
                self.replay_storage.add(time_step)
                # try to save snapshot
                if self.cfg.save_snapshot:
                    self.save_snapshot()
                episode_step = 0
                episode_reward = 0
            # try to evaluate
            if eval_every_step(self.global_step):
                self.logger.log(
                    "eval_total_time", self.timer.total_time(), self.global_frame
                )
                if self.benchmark == "dmc":
                    self.dmc_eval()
                else:
                    self.mw_eval()
            # sample action
            with torch.no_grad(), utils.EvalMode(self.agent):
                action = self.agent.act(
                    time_step.observation,
                    time_step.state,
                    self.global_step,
                    t0=is_first_step,
                    eval_mode=False,
                )
            # try to update the agent
            if not seed_until_step(self.global_step):
                metrics = self.agent.update(self.replay_iter, self.global_step)
                self.logger.log_metrics(metrics, self.global_frame, phase="train")
            # take env step
            episode_step += 1
            self._global_step += 1
            time_step = self.train_env.step(action)
            is_first_step = False

            episode_reward += time_step.reward
            self.replay_storage.add(time_step)

    def save_snapshot(self):
        snapshot = self.work_dir / "snapshot.pt"
        keys_to_save = ["agent", "timer", "_global_step", "_global_episode"]
        payload = {key: self.__dict__[key] for key in keys_to_save}
        with snapshot.open("wb") as snapshot_file:
            torch.save(payload, snapshot_file)

    def load_snapshot(self):
        snapshot = self.work_dir / "snapshot.pt"
        with snapshot.open("rb") as snapshot_file:
            payload = torch.load(snapshot_file)
        for key, value in payload.items():
            self.__dict__[key] = value


@hydra.main(config_path="cfgs", config_name="config")
def main(cfg):
    root_dir = Path.cwd()
    workspace = Workspace(cfg)
    snapshot = root_dir / "snapshot.pt"
    if snapshot.exists():
        print(f"resuming: {snapshot}")
        workspace.load_snapshot()
    workspace.train()


if __name__ == "__main__":
    main()
