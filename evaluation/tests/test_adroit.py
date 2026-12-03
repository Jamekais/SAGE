"""Check Adroit's original episode success thresholds and wrapper settings."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from evaluate import make_environment
from envs.adroit import AdroitEnv


class FakeAdroitEnv:
    render_video = AdroitEnv.render_video

    def __init__(self, goal_counts):
        self.goal_counts = goal_counts
        self.observation = np.arange(9 * 84 * 84, dtype=np.int64).reshape(9, 84, 84)
        self.observation = (self.observation % 256).astype(np.uint8)
        self.closed = False

    def observation_spec(self):
        return SimpleNamespace(shape=self.observation.shape)

    def action_spec(self):
        return SimpleNamespace(shape=(26,))

    def reset(self):
        self.steps = 0
        return SimpleNamespace(observation=self.observation)

    def step(self, action):
        self.action = action.copy()
        count = self.goal_counts[self.steps]
        self.steps += 1
        return SimpleNamespace(observation=self.observation, reward=0.75,
                               n_goal_achieved=count,
                               last=lambda: self.steps == len(self.goal_counts))

    def close(self):
        self.closed = True


class AdroitTests(unittest.TestCase):
    def make_environment(self, task, raw):
        with patch('envs.adroit.AdroitEnv', return_value=raw) as factory:
            environment = make_environment('adroit', task, (9, 84, 84))
        factory.assert_called_once_with(task + '-v0', num_repeats=2, num_frames=3,
                                        device='cpu', reward_rescale=True, seed=None)
        return environment

    def test_seed_reproduces_a_sequence_without_repeating_each_reset(self):
        class SeededEnvironment(FakeAdroitEnv):
            def __init__(self, seed):
                super().__init__([0])
                self.rng = np.random.default_rng(seed)

            def reset(self):
                super().reset()
                self.observation = self.rng.integers(0, 256, (9, 84, 84), dtype=np.uint8)
                return SimpleNamespace(observation=self.observation)

        def sequence(seed):
            with patch('envs.adroit.AdroitEnv',
                       side_effect=lambda *args, **kwargs: SeededEnvironment(kwargs['seed'])):
                environment = make_environment('adroit', 'hammer', (9, 84, 84), seed=seed)
            try:
                return [environment.reset().observation.copy() for _ in range(3)]
            finally:
                environment.close()

        first, repeated, changed = sequence(42), sequence(42), sequence(43)
        for expected, actual in zip(first, repeated):
            np.testing.assert_array_equal(expected, actual)
        self.assertFalse(np.array_equal(first[0], first[1]))
        self.assertFalse(np.array_equal(first[0], changed[0]))

    def test_preserves_native_pixels_actions_and_scaled_reward(self):
        raw = FakeAdroitEnv([0])
        environment = self.make_environment('hammer', raw)
        first = environment.reset()
        np.testing.assert_array_equal(first.observation, raw.observation)
        self.assertFalse(first.success)
        action = np.linspace(-1, 1, 26, dtype=np.float32)
        result = environment.step(action)
        np.testing.assert_array_equal(raw.action, action)
        np.testing.assert_array_equal(result.observation, raw.observation)
        self.assertEqual(result.reward, 0.75)
        self.assertTrue(result.done)
        self.assertFalse(result.success)
        environment.close()
        self.assertTrue(raw.closed)

    def test_success_requires_more_than_the_original_goal_count(self):
        for task, counts in (('pen', [2] * 10 + [1]),
                             ('hammer', [2] * 12 + [1, 1]),
                             ('door', [2] * 12 + [1, 1])):
            with self.subTest(task=task):
                raw = FakeAdroitEnv(counts)
                environment = self.make_environment(task, raw)
                environment.reset()
                for _ in counts[:-1]:
                    step = environment.step(np.zeros(26))
                    self.assertFalse(step.success)
                step = environment.step(np.zeros(26))
                self.assertTrue(step.success)
                self.assertTrue(step.done)
                environment.reset()
                self.assertFalse(environment.step(np.zeros(26)).success)

    def test_requires_reset_and_valid_action_shape(self):
        environment = self.make_environment('door', FakeAdroitEnv([0]))
        with self.assertRaisesRegex(RuntimeError, 'Reset'):
            environment.step(np.zeros(26))
        environment.reset()
        with self.assertRaisesRegex(ValueError, 'Action shape'):
            environment.step(np.zeros(24))
        environment.step(np.zeros(26))
        with self.assertRaisesRegex(RuntimeError, 'Reset'):
            environment.step(np.zeros(26))

    def test_video_render_preserves_policy_pixels_and_does_not_advance_the_episode(self):
        raw = FakeAdroitEnv([0])
        environment = self.make_environment('pen', raw)
        first = environment.reset()
        original = first.observation.copy()
        pixels = np.arange(3 * 300 * 300).reshape(3, 300, 300).astype(np.uint8)
        with patch.object(raw, 'get_pixels_with_width_height', create=True,
                          return_value=pixels) as render:
            video = environment.render_video(width=300, height=300)
        render.assert_called_once_with(300, 300)
        self.assertEqual(video.shape, (300, 300, 3))
        np.testing.assert_array_equal(video, pixels.transpose(1, 2, 0))
        np.testing.assert_array_equal(first.observation, original)
        self.assertEqual(raw.steps, 0)


if __name__ == '__main__':
    unittest.main()
