"""Check the original pixel preprocessing and Gymnasium episode boundaries."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from evaluate import make_environment
from envs import mw


class FakeEnvironment:
    def __init__(self, stop_at=None):
        self.action_space = SimpleNamespace(
            shape=(4,), low=np.array([-2, -1, 0, -3], dtype=np.float32),
            high=np.array([2, 3, 4, 1], dtype=np.float32))
        self.unwrapped = SimpleNamespace(model=SimpleNamespace(cam_pos=np.zeros((3, 3))))
        self.stop_at = stop_at
        self.actions = []
        self.closed = False

    def reset(self, seed=None):
        self.steps = 0
        self.reset_seed = seed
        return np.zeros(39), {}

    def render(self):
        return np.full((4, 4, 3), 10 + self.steps % 200, dtype=np.uint8)

    def step(self, action):
        self.steps += 1
        self.actions.append(action.copy())
        terminated = self.steps == self.stop_at
        return np.zeros(39), float(self.steps), terminated, False, {'success': self.steps == 1}

    def close(self):
        self.closed = True


class MetaWorldTests(unittest.TestCase):
    def make_environment(self, raw):
        with patch('envs.mw._create_environment', return_value=raw), \
             patch.dict(mw.MW_STATE_EXTRACTORS, {
                 'basketball': lambda *args: (np.zeros(84, dtype=np.float32), None)}):
            return make_environment('metaworld', 'basketball', (9, 4, 4))

    def test_reset_zero_pads_history_and_sets_original_camera(self):
        raw = FakeEnvironment()
        environment = self.make_environment(raw)
        first = environment.reset()
        np.testing.assert_array_equal(raw.unwrapped.model.cam_pos[2], [0.75, 0.075, 0.7])
        self.assertTrue(np.all(first.observation[:6] == 0))
        self.assertTrue(np.all(first.observation[6:] == 10))
        self.assertFalse(first.done)
        self.assertFalse(first.success)

    def test_repeat_sums_rewards_preserves_success_and_stacks_once(self):
        raw = FakeEnvironment()
        environment = self.make_environment(raw)
        first = environment.reset()
        action = np.array([-1, 0, 1, -1], dtype=np.float32)
        result = environment.step(action)
        self.assertEqual(raw.steps, 2)
        self.assertEqual(result.reward, 3.0)
        self.assertTrue(result.success)
        for actual in raw.actions:
            np.testing.assert_array_equal(actual, [-2, 1, 4, -3])
        self.assertTrue(np.all(result.observation[:3] == 0))
        self.assertTrue(np.all(result.observation[3:6] == 10))
        self.assertTrue(np.all(result.observation[6:] == 12))
        self.assertTrue(np.all(first.observation[:6] == 0))

    def test_native_termination_stops_the_action_repeat(self):
        raw = FakeEnvironment(stop_at=1)
        environment = self.make_environment(raw)
        environment.reset()
        result = environment.step(np.zeros(4))
        self.assertTrue(result.done)
        self.assertEqual(raw.steps, 1)
        self.assertEqual(result.reward, 1.0)
        with self.assertRaisesRegex(RuntimeError, 'Reset'):
            environment.step(np.zeros(4))

    def test_episode_is_limited_to_250_decisions(self):
        raw = FakeEnvironment()
        environment = self.make_environment(raw)
        environment.reset()
        for decision in range(250):
            result = environment.step(np.zeros(4))
            self.assertEqual(result.done, decision == 249)
        self.assertEqual(raw.steps, 500)
        environment.close()
        self.assertTrue(raw.closed)

    def test_video_uses_a_separate_renderer_and_preserves_policy_pixels(self):
        raw = FakeEnvironment()
        raw.unwrapped.data = object()
        visual = SimpleNamespace(offwidth=4, offheight=4)
        raw.unwrapped.model.vis = SimpleNamespace(global_=visual)
        observation_viewer = Mock()
        raw.unwrapped.mujoco_renderer = SimpleNamespace(viewer=observation_viewer)
        environment = self.make_environment(raw)
        first = environment.reset()
        expected = first.observation.copy()
        renderer = Mock()
        renderer.render.return_value = np.zeros((300, 300, 3), dtype=np.uint8)

        def create_renderer(model, height, width):
            self.assertGreaterEqual(model.vis.global_.offwidth, width)
            self.assertGreaterEqual(model.vis.global_.offheight, height)
            return renderer

        factory = Mock(side_effect=create_renderer)
        with patch.dict('sys.modules', {'mujoco': SimpleNamespace(Renderer=factory)}):
            video = environment.render_video(width=300, height=300)
            environment.render_video(width=300, height=300)
        factory.assert_called_once_with(raw.unwrapped.model, height=300, width=300)
        self.assertEqual((visual.offwidth, visual.offheight), (4, 4))
        self.assertEqual(observation_viewer.make_context_current.call_count, 2)
        renderer.update_scene.assert_called_with(raw.unwrapped.data, camera='corner2')
        self.assertEqual(video.shape, (300, 300, 3))
        self.assertEqual(raw.steps, 0)
        np.testing.assert_array_equal(first.observation, expected)
        following = environment.step(np.zeros(4))
        self.assertEqual(following.observation.shape, (9, 4, 4))
        self.assertTrue(np.all(following.observation[-3:] == 12))
        environment.close()
        renderer.close.assert_called_once()
        self.assertTrue(raw.closed)


if __name__ == '__main__':
    unittest.main()
