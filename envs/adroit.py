"""Adroit environment with stacked pixels and simulator state."""

from typing import Any, NamedTuple
from pathlib import Path
import sys

# Resolve the bundled dependencies from this repository, including from evaluation/.
for _package in ('mjrl', 'mj_envs'):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'rrl-dependencies' / _package))

import mj_envs  # noqa: F401  # Registers the Adroit tasks with Gym.
import numpy as np
import torch
from dm_env import StepType, specs
from mjrl.utils.gym_env import GymEnv

from rrl_local.rrl_multicam import BasicAdroitEnv

_IMAGE_SIZE = 84
_REWARD_SCALE = 1 / 20
_CAMERAS_BY_TASK = {
    "hammer-v0": ("top",),
    "door-v0": ("top",),
    "pen-v0": ("vil_camera",),
}
_STATE_DIM_BY_TASK = {
    "hammer-v0": 72,
    "door-v0": 63,
    "pen-v0": 64,
}


class ExtendedTimeStepAdroit(NamedTuple):
    step_type: Any
    reward: Any
    discount: Any
    observation: Any
    state: Any
    action: Any
    n_goal_achieved: Any
    time_limit_reached: Any

    def first(self):
        return self.step_type == StepType.FIRST

    def mid(self):
        return self.step_type == StepType.MID

    def last(self):
        return self.step_type == StepType.LAST

    def __getitem__(self, attr):
        return getattr(self, attr)


class AdroitEnv:
    """Expose Adroit observations through the training time-step interface."""

    def __init__(
        self,
        env_name,
        num_repeats=2,
        num_frames=3,
        device=None,
        reward_rescale=False,
        seed=None,
    ):
        camera_names = list(_CAMERAS_BY_TASK[env_name])
        self.env_name = env_name
        self.reward_rescale_factor = _REWARD_SCALE if reward_rescale else 1

        env = GymEnv(env_name)
        if seed is not None:
            env.set_seed(seed)

        height, width = _IMAGE_SIZE, _IMAGE_SIZE
        latent_dim = height * width * len(camera_names) * num_frames
        env = BasicAdroitEnv(
            env,
            cameras=camera_names,
            height=height,
            width=width,
            latent_dim=latent_dim,
            hybrid_state=True,
            test_image=False,
            channels_first=True,
            num_repeats=num_repeats,
            num_frames=num_frames,
            device=device,
        )

        self._env = env
        self.obs_dim = env.spec.observation_dim

        self.act_dim = env.spec.action_dim
        self.horizon = env.spec.horizon
        num_channels = len(camera_names) * 3 * num_frames
        self.state_dim = _STATE_DIM_BY_TASK[env_name]
        self._obs_spec = specs.BoundedArray(
            shape=(num_channels, height, width),
            dtype="uint8",
            name="observation",
            minimum=0,
            maximum=255,
        )

        self._state_spec = specs.Array(
            shape=(self.state_dim,), dtype="float32", name="state"
        )
        self._action_spec = specs.BoundedArray(
            shape=(self.act_dim,),
            dtype="float32",
            name="action",
            minimum=-1.0,
            maximum=1.0,
        )

    def reset(self):
        obs_pixels, _ = self._env.reset()
        state = self.get_env_state()
        action_spec = self.action_spec()
        action = np.zeros(action_spec.shape, dtype=action_spec.dtype)

        time_step = ExtendedTimeStepAdroit(
            observation=obs_pixels,
            state=state,
            step_type=StepType.FIRST,
            action=action,
            reward=0.0,
            discount=1.0,
            n_goal_achieved=0,
            time_limit_reached=False,
        )
        return time_step

    def get_pixels_with_width_height(self, w, h):
        return self._env.get_pixels_with_width_height(w, h)

    def get_env_state(self):
        state_components = self._env.get_env_state()
        state = np.concatenate(
            [
                np.asarray(v, dtype=np.float32).reshape(-1)
                for v in state_components.values()
            ]
        ).astype(np.float32)
        return state

    def step(self, action, force_step_type=None, debug=False):
        obs_all, reward, done, env_info = self._env.step(action)
        obs_pixels, _ = obs_all
        state = self.get_env_state()

        discount = 1.0
        n_goal_achieved = env_info["n_goal_achieved"]
        time_limit_reached = (
            env_info["TimeLimit.truncated"]
            if "TimeLimit.truncated" in env_info
            else False
        )
        if done:
            step_type = StepType.LAST
        else:
            step_type = StepType.MID

        if done and not time_limit_reached:
            discount = 0.0

        if force_step_type is not None:
            if force_step_type == "mid":
                step_type = StepType.MID
            elif force_step_type == "last":
                step_type = StepType.LAST
            else:
                step_type = StepType.FIRST

        reward = reward * self.reward_rescale_factor

        time_step = ExtendedTimeStepAdroit(
            observation=obs_pixels,
            state=state,
            step_type=step_type,
            action=action,
            reward=reward,
            discount=discount,
            n_goal_achieved=n_goal_achieved,
            time_limit_reached=time_limit_reached,
        )

        if debug:
            return obs_all, reward, done, env_info
        return time_step

    def observation_spec(self):
        return self._obs_spec

    def state_spec(self):
        return self._state_spec

    def action_spec(self):
        return self._action_spec

    def set_env_state(self, state):
        self._env.set_env_state(state)

    def render_video(self, width, height):
        return self.get_pixels_with_width_height(width, height).transpose(1, 2, 0)

    def close(self):
        self._env._env.env.close()


def make(task_name, frame_stack, action_repeat, seed, device=torch.device("cuda")):
    env_name = task_name + "-v0"
    env = AdroitEnv(
        env_name,
        num_repeats=action_repeat,
        num_frames=frame_stack,
        device=device,
        reward_rescale=True,
        seed=seed,
    )
    return env


if __name__ == "__main__":
    env = make("hammer", 3, 2, 0)
    action_spec = env.action_spec()
    time_step = env.reset()
    state = env.get_env_state()

    action = np.random.uniform(
        low=action_spec.minimum, high=action_spec.maximum, size=action_spec.shape
    ).astype(action_spec.dtype)
    time_step = env.step(action)
