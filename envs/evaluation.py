"""Expose shared training environments through a small evaluation interface."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class TimeStep:
    observation: np.ndarray
    reward: float = 0.0
    done: bool = False
    success: Optional[bool] = None


class EvaluationEnvironment:
    def __init__(self, environment, benchmark, task):
        self._env = environment
        self._benchmark = benchmark
        self.observation_shape = tuple(environment.observation_spec().shape)
        self.action_shape = tuple(environment.action_spec().shape)
        self._threshold = 20 if task == 'pen' else 25
        self._done = True

    def reset(self):
        time_step = self._env.reset()
        self._goals = 0
        self._done = False
        return TimeStep(time_step.observation.copy(),
                        success=None if self._benchmark == 'dmc' else False)

    def step(self, action):
        if self._done:
            raise RuntimeError('Reset the environment before stepping')
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_shape:
            raise ValueError('Action shape {} does not match {}'.format(
                action.shape, self.action_shape))
        time_step = self._env.step(action)
        self._done = bool(time_step.last())
        if self._benchmark == 'dmc':
            success = None
        elif self._benchmark == 'adroit':
            # The training wrapper counts goals across both repeated actions.
            self._goals += int(time_step.n_goal_achieved)
            success = self._goals > self._threshold
        else:
            success = bool(time_step.success)
        return TimeStep(time_step.observation.copy(), float(time_step.reward),
                        self._done, success)

    def render_video(self, width, height):
        return self._env.render_video(width, height)

    def close(self):
        self._env.close()
