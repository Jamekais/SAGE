"""DeepMind Control Suite environments and observation wrappers."""

import glob
import os
import random
from collections import deque
from pathlib import Path

# Select EGL before importing dm_control.
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MUJOCO_GL"] = "egl"

import cv2
import dm_env
import numpy as np
import tqdm
from dm_control import manipulation, suite
from dm_control.suite.wrappers import action_scale, pixels
from dm_env import specs

from envs.timestep import ExtendedTimeStep

# Resolve from the repository so Hydra's working-directory changes do not affect loading.
_DISTRACTOR_VIDEO_DIRECTORY = str(Path(__file__).resolve().parents[1] / "distractors")
_DISTRACTOR_FRAME_COUNT = 50_000


def cv2_vread(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # (H, W, 3)
        frames.append(frame)
    cap.release()
    if len(frames) == 0:
        raise ValueError(f"No frames read from video: {video_path}")

    return np.stack(frames, axis=0)


class RandomVideoSource:
    """Sample background frames from MP4 distractor videos."""

    def __init__(self, image_width, filepath, total_frames=None):
        self.total_frames = total_frames
        self.shape = (image_width, image_width)
        self.filelist = sorted(glob.glob(os.path.join(filepath, "*.mp4")))
        self.build_arr()
        self.current_idx = 0
        self.reset()

    def build_arr(self):
        if not self.total_frames:
            self.total_frames = 0
            self.arr = None
            random.shuffle(self.filelist)
            for video_path in tqdm.tqdm(
                self.filelist, desc="Loading videos for natural", position=0
            ):
                frames = cv2_vread(video_path)
                local_arr = np.zeros(
                    (frames.shape[0], self.shape[0], self.shape[1]) + ((3,))
                )
                for i in tqdm.tqdm(
                    range(frames.shape[0]), desc="video frames", position=1
                ):
                    # OpenCV expects the target size in (width, height) order.
                    local_arr[i] = cv2.resize(frames[i], (self.shape[1], self.shape[0]))
                if self.arr is None:
                    self.arr = local_arr
                else:
                    self.arr = np.concatenate([self.arr, local_arr], 0)
                self.total_frames += local_arr.shape[0]
        else:
            self.arr = np.zeros(
                (self.total_frames, self.shape[0], self.shape[1]) + ((3,))
            )
            total_frame_i = 0
            file_i = 0
            with tqdm.tqdm(
                total=self.total_frames, desc="Loading videos for natural"
            ) as pbar:
                while total_frame_i < self.total_frames:
                    if file_i % len(self.filelist) == 0:
                        random.shuffle(self.filelist)
                    video_path = self.filelist[file_i % len(self.filelist)]
                    file_i += 1
                    frames = cv2_vread(video_path)
                    for frame_i in range(frames.shape[0]):
                        if total_frame_i >= self.total_frames:
                            break
                        self.arr[total_frame_i] = cv2.resize(
                            frames[frame_i], (self.shape[1], self.shape[0])
                        )
                        pbar.update(1)
                        total_frame_i += 1

    def reset(self):
        self._loc = np.random.randint(0, self.total_frames)

    def get_image(self):
        img = self.arr[self._loc % self.total_frames]
        self._loc += 1
        return img


class ActionRepeatWrapper(dm_env.Environment):
    def __init__(self, env, num_repeats):
        self._env = env
        self._num_repeats = num_repeats

    def step(self, action):
        reward = 0.0
        discount = 1.0
        for _ in range(self._num_repeats):
            time_step = self._env.step(action)
            reward += (time_step.reward or 0.0) * discount
            discount *= time_step.discount
            if time_step.last():
                break
        return time_step._replace(reward=reward, discount=discount)

    def observation_spec(self):
        return self._env.observation_spec()

    def action_spec(self):
        return self._env.action_spec()

    def reset(self):
        return self._env.reset()

    def __getattr__(self, name):
        return getattr(self._env, name)


class FrameStackWrapper(dm_env.Environment):
    def __init__(self, env, num_frames, image_width, pixels_key="pixels", noise=False):
        self._env = env
        self._num_frames = num_frames
        self._frames = deque([], maxlen=num_frames)
        self._pixels_key = pixels_key
        self._noise = noise
        self._background_source = (
            RandomVideoSource(
                image_width,
                _DISTRACTOR_VIDEO_DIRECTORY,
                total_frames=_DISTRACTOR_FRAME_COUNT,
            )
            if noise
            else None
        )
        wrapped_obs_spec = env.observation_spec()
        assert pixels_key in wrapped_obs_spec

        pixels_shape = wrapped_obs_spec[pixels_key].shape

        state_length = 0
        for key, array in wrapped_obs_spec.items():
            if key != pixels_key:
                state_length += int(np.prod(array.shape))

        # remove batch dim
        if len(pixels_shape) == 4:
            pixels_shape = pixels_shape[1:]

        self._obs_spec = specs.BoundedArray(
            shape=np.concatenate(
                [[pixels_shape[2] * num_frames], pixels_shape[:2]], axis=0
            ),
            dtype=np.uint8,
            minimum=0,
            maximum=255,
            name="observation",
        )
        self._state_spec = specs.BoundedArray(
            shape=np.array([state_length]),
            dtype=np.float32,
            minimum=-np.inf,
            maximum=np.inf,
            name="state",
        )

    def _transform_observation(self, time_step):
        assert len(self._frames) == self._num_frames
        obs = np.concatenate(list(self._frames), axis=0)
        time_step.observation[self._pixels_key] = obs
        return time_step

    def _extract_pixels(self, time_step):
        obs = time_step.observation[self._pixels_key]
        # remove batch dim
        if len(obs.shape) == 4:
            obs = obs[0]
        if self._noise:
            mask = np.logical_and(
                (obs[:, :, 2] > obs[:, :, 1]), (obs[:, :, 2] > obs[:, :, 0])
            )  # hardcoded for dmc
            bg = self._background_source.get_image()
            obs[mask] = bg[mask]
        return obs.transpose(2, 0, 1).copy()

    def reset(self):
        time_step = self._env.reset()
        pixels = self._extract_pixels(time_step)
        for _ in range(self._num_frames):
            self._frames.append(pixels)
        return self._transform_observation(time_step)

    def step(self, action):
        time_step = self._env.step(action)
        pixels = self._extract_pixels(time_step)
        self._frames.append(pixels)
        return self._transform_observation(time_step)

    def state_spec(self):
        return self._state_spec

    def observation_spec(self):
        return self._obs_spec

    def action_spec(self):
        return self._env.action_spec()

    def __getattr__(self, name):
        return getattr(self._env, name)


class ActionDTypeWrapper(dm_env.Environment):
    def __init__(self, env, dtype):
        self._env = env
        wrapped_action_spec = env.action_spec()
        self._action_spec = specs.BoundedArray(
            wrapped_action_spec.shape,
            dtype,
            wrapped_action_spec.minimum,
            wrapped_action_spec.maximum,
            "action",
        )

    def step(self, action):
        action = action.astype(self._env.action_spec().dtype)
        return self._env.step(action)

    def observation_spec(self):
        return self._env.observation_spec()

    def action_spec(self):
        return self._action_spec

    def reset(self):
        return self._env.reset()

    def __getattr__(self, name):
        return getattr(self._env, name)


class ExtendedTimeStepWrapper(dm_env.Environment):
    def __init__(self, env, name):
        self._env = env
        self._name = name

    def reset(self):
        time_step = self._env.reset()
        return self._augment_time_step(time_step)

    def step(self, action):
        time_step = self._env.step(action)
        return self._augment_time_step(time_step, action)

    def _augment_time_step(self, time_step, action=None):
        if action is None:
            action_spec = self.action_spec()
            action = np.zeros(action_spec.shape, dtype=action_spec.dtype)

        state = np.concatenate(
            [
                np.atleast_1d(v).ravel()
                for k, v in time_step.observation.items()
                if k != self._pixels_key
            ]
        ).astype(np.float32)

        return ExtendedTimeStep(
            observation=time_step.observation[self._pixels_key],
            state=state,
            step_type=time_step.step_type,
            action=action,
            reward=time_step.reward or 0.0,
            success=1.0,
        )

    def observation_spec(self):
        return self._env.observation_spec()

    def state_spec(self):
        return self._env.state_spec()

    def action_spec(self):
        return self._env.action_spec()

    def __getattr__(self, name):
        return getattr(self._env, name)

    def render_video(self, width, height):
        domain = self._name.split('_', 1)[0]
        return self.physics.render(height=height, width=width,
                                   camera_id=2 if domain == 'quadruped' else 0)

    def close(self):
        self.physics.free()


def make(name, frame_stack, action_repeat, seed, image_width=84, noise=False,
         image_height=None):
    """Create a DMC environment with pixels, state, and normalized actions."""
    domain, task = name.split("_", 1)
    domain = dict(cup="ball_in_cup").get(domain, domain)
    if (domain, task) in suite.ALL_TASKS:
        env = suite.load(
            domain, task, task_kwargs={"random": seed}, visualize_reward=False
        )
        pixels_key = "pixels"
    else:
        name = f"{domain}_{task}_vision"
        env = manipulation.load(name, seed=seed)
        pixels_key = "front_close"
    env = ActionDTypeWrapper(env, np.float32)
    env = ActionRepeatWrapper(env, action_repeat)
    env = action_scale.Wrapper(env, minimum=-1.0, maximum=+1.0)
    if (domain, task) in suite.ALL_TASKS:
        # Use a closer camera for quadruped tasks.
        camera_id = dict(quadruped=2).get(domain, 0)
        render_kwargs = dict(height=image_height or image_width, width=image_width,
                             camera_id=camera_id)
        env = pixels.Wrapper(env, pixels_only=False, render_kwargs=render_kwargs)
    env = FrameStackWrapper(env, frame_stack, image_width, pixels_key, noise=noise)
    env = ExtendedTimeStepWrapper(env, name)
    return env
