"""Meta-World environments with stacked pixels and simulator state."""

import os

# Select EGL before importing Meta-World and MuJoCo.
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MUJOCO_GL"] = "egl"

import gymnasium as gym
import numpy as np
from dm_env import StepType, specs
from gymnasium import spaces

from envs import mw_state_func
from envs.timestep import ExtendedTimeStep

_EPISODE_LIMIT_STEPS = 250
_CAMERA_POSITION = (0.75, 0.075, 0.7)

MW_STATE_DIMENSIONS = {
    "disassemble": 81,
    "soccer": 78,
    "basketball": 84,
    "hand-insert": 65,
}
MW_STATE_EXTRACTORS = {
    "disassemble": mw_state_func.get_disassemble_state,
    "soccer": mw_state_func.get_soccer_state,
    "basketball": mw_state_func.get_basketball_state,
    "hand-insert": mw_state_func.get_hand_insert_state,
}


def _create_environment(task, height, width, seed=None):
    import metaworld  # noqa: F401  # Registers Meta-World/MT1 only when needed.

    return gym.make(
        "Meta-World/MT1", env_name=task + "-v3", seed=seed,
        render_mode="rgb_array", camera_name="corner2", width=width, height=height,
        max_episode_steps=500, terminate_on_success=False, disable_env_checker=True,
    )


class MetaWorldEnv:
    def __init__(self, env_name, seed=None, action_repeat=1, image_size=(84, 84)):
        self._camera_name = "corner2"
        assert env_name in MW_STATE_EXTRACTORS, "env not exist!"

        self._env = _create_environment(env_name, image_size[1], image_size[0], seed)
        self._reset_seed = seed
        self._state_dim = MW_STATE_DIMENSIONS[env_name]
        self._image_size = image_size
        self._action_repeat = action_repeat
        self._extract_state = MW_STATE_EXTRACTORS[env_name]
        self._video_renderer = None
        self._video_shape = None

    @property
    def obs_space(self):
        observation_spaces = {
            "image": gym.spaces.Box(0, 255, self._image_size[::-1] + (3,), dtype=np.uint8),
            "reward": gym.spaces.Box(-np.inf, np.inf, (), dtype=np.float32),
            "is_first": gym.spaces.Box(0, 1, (), dtype=bool),
            "is_last": gym.spaces.Box(0, 1, (), dtype=bool),
            "is_terminal": gym.spaces.Box(0, 1, (), dtype=bool),
            "state": gym.spaces.Box(
                -np.inf, np.inf, (self._state_dim,), dtype=np.float32
            ),
            "success": gym.spaces.Box(0, 1, (), dtype=bool),
        }
        return observation_spaces

    @property
    def act_space(self):
        return self._env.action_space

    def step(self, action):
        reward, success = 0.0, 0.0
        done = terminated = False
        for _ in range(self._action_repeat):
            _, step_reward, terminated, truncated, info = self._env.step(action)
            success += float(info["success"])
            reward += step_reward or 0.0
            done = bool(terminated or truncated)
            if done:
                break
        success = min(success, 1.0)
        assert success in [0.0, 1.0]

        image = self._render_image()
        state, _ = self._extract_state(self._env, True)

        obs = {
            "reward": reward,
            "is_first": False,
            "is_last": done,
            "is_terminal": bool(terminated),
            "image": image,
            "state": state.astype(np.float32),
            "success": bool(success),
        }
        return obs

    def reset(self):
        self._env.unwrapped.model.cam_pos[2][:] = _CAMERA_POSITION
        self._env.reset(seed=self._reset_seed)
        self._reset_seed = None
        image = self._render_image()
        state, _ = self._extract_state(self._env, True)
        obs = {
            "reward": 0.0,
            "is_first": True,
            "is_last": False,
            "is_terminal": False,
            "image": image,
            "state": state.astype(np.float32),
            "success": False,
        }
        return obs

    def _render_image(self):
        image = np.asarray(self._env.render())
        expected = self._image_size[::-1] + (3,)
        if image.shape != expected or image.dtype != np.uint8:
            raise ValueError('Expected uint8 RGB frame {}, got {} {}'.format(
                expected, image.shape, image.dtype))
        return image

    def render_video(self, width, height):
        import mujoco

        raw = self._env.unwrapped
        observation_viewer = raw.mujoco_renderer.viewer
        try:
            if self._video_renderer is None or self._video_shape != (height, width):
                if self._video_renderer is not None:
                    self._video_renderer.close()
                # Size only the video context; preserve policy-renderer settings.
                visual = raw.model.vis.global_
                buffer_size = (visual.offwidth, visual.offheight)
                try:
                    visual.offwidth = max(width, visual.offwidth)
                    visual.offheight = max(height, visual.offheight)
                    self._video_renderer = mujoco.Renderer(
                        raw.model, height=height, width=width)
                finally:
                    visual.offwidth, visual.offheight = buffer_size
                self._video_shape = (height, width)
            self._video_renderer.update_scene(raw.data, camera=self._camera_name)
            return self._video_renderer.render()
        finally:
            if observation_viewer is not None:
                observation_viewer.make_context_current()

    def close(self):
        try:
            if self._video_renderer is not None:
                self._video_renderer.close()
                self._video_renderer = None
        finally:
            self._env.close()


class NormalizeAction:
    def __init__(self, env):
        self._env = env
        space = env.act_space
        self._mask = np.isfinite(space.low) & np.isfinite(space.high)
        self._low = np.where(self._mask, space.low, -1)
        self._high = np.where(self._mask, space.high, 1)
        low = np.where(self._mask, -np.ones_like(self._low), self._low)
        high = np.where(self._mask, np.ones_like(self._low), self._high)
        self._space = gym.spaces.Box(low, high, dtype=np.float32)

    @property
    def act_space(self):
        return self._space

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        try:
            return getattr(self._env, name)
        except AttributeError:
            raise ValueError(name)

    def step(self, action):
        original_action = (action + 1) / 2 * (self._high - self._low) + self._low
        original_action = np.where(self._mask, original_action, action)
        return self._env.step(original_action)


class TimeLimit:
    def __init__(self, env, duration=_EPISODE_LIMIT_STEPS):
        self._env = env
        self._duration = duration
        self._step = None

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        try:
            return getattr(self._env, name)
        except AttributeError:
            raise ValueError(name)

    def step(self, action):
        assert self._step is not None, "Must reset environment."
        obs = self._env.step(action)
        self._step += 1
        if self._duration and self._step >= self._duration:
            obs["is_last"] = True
        if obs["is_last"]:
            self._step = None
        return obs

    def reset(self):
        self._step = 0
        return self._env.reset()


class MetaWorldFrameStack:
    def __init__(self, env, frame_stack=3):
        self._env = env
        self.frame_stack = frame_stack
        image_space = env.obs_space["image"]
        low = np.repeat(image_space.low, self.frame_stack, axis=-1)
        high = np.repeat(image_space.high, self.frame_stack, axis=-1)
        self._stacked_pixels = np.zeros(low.shape, low.dtype)
        self.observation_space = spaces.Box(
            low=np.transpose(low, (2, 0, 1)),
            high=np.transpose(high, (2, 0, 1)),
            dtype=np.uint8,
        )

    def observation_spec(self):
        return specs.BoundedArray(
            shape=self.observation_space.shape,
            dtype=np.uint8,
            minimum=0,
            maximum=255,
            name="observation",
        )

    def state_spec(self):
        return specs.BoundedArray(
            shape=self._env.obs_space["state"].shape,
            dtype=np.float32,
            minimum=self._env.obs_space["state"].low,
            maximum=self._env.obs_space["state"].high,
            name="state",
        )

    def action_spec(self):
        return specs.BoundedArray(
            shape=self._env.act_space.shape,
            dtype=np.float32,
            minimum=self._env.act_space.low,
            maximum=self._env.act_space.high,
            name="action",
        )

    def reset(self):
        time_step = self._env.reset()
        obs = time_step["image"]
        state = time_step["state"]
        self._stacked_pixels[...] = 0
        self._stacked_pixels[..., -obs.shape[-1] :] = obs
        return ExtendedTimeStep(
            observation=np.transpose(self._stacked_pixels, (2, 0, 1)),
            state=state,
            step_type=StepType.FIRST,
            action=np.zeros(self.action_spec().shape, dtype=self.action_spec().dtype),
            reward=0.0,
            success=time_step["success"],
        )

    def step(self, action):
        time_step = self._env.step(action)
        obs = time_step["image"]
        state = time_step["state"]
        self._stacked_pixels = np.roll(
            self._stacked_pixels, shift=-obs.shape[-1], axis=-1
        )
        self._stacked_pixels[..., -obs.shape[-1] :] = obs

        if time_step["is_first"]:
            step_type = StepType.FIRST
        elif time_step["is_last"]:
            step_type = StepType.LAST
        else:
            step_type = StepType.MID

        return ExtendedTimeStep(
            observation=np.transpose(self._stacked_pixels, (2, 0, 1)),
            state=state,
            step_type=step_type,
            action=action,
            reward=time_step["reward"],
            success=time_step["success"],
        )

    def render_video(self, width, height):
        return self._env.render_video(width, height)

    def close(self):
        self._env.close()


def make(name, frame_stack, action_repeat, seed, image_width=84, image_height=None):
    """Create a Meta-World environment with a 250-step time limit."""
    env = MetaWorldEnv(name, seed, action_repeat, (image_width, image_height or image_width))
    env = NormalizeAction(env)
    env = TimeLimit(env, _EPISODE_LIMIT_STEPS)
    env = MetaWorldFrameStack(env, frame_stack)
    return env


if __name__ == "__main__":
    env = MetaWorldEnv("disassemble", 100, 0, (300, 300))
    env = NormalizeAction(env)
    env = TimeLimit(env, _EPISODE_LIMIT_STEPS)
    env = MetaWorldFrameStack(env)

    action_spec = env.action_spec()

    time_step = env.reset()
    for i in range(200):
        action = np.random.uniform(
            low=action_spec.minimum, high=action_spec.maximum, size=action_spec.shape
        ).astype(action_spec.dtype)

        time_step = env.step(action)
