import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import evaluate as evaluation
from envs import TimeStep, make_environment, normalize_task
from evaluate import evaluate


class FixedAgent:
    observation_shape = (9, 84, 84)
    action_shape = (2,)

    def act(self, observation, state, step, eval_mode):
        assert state is None and eval_mode is True
        assert observation.shape == self.observation_shape
        return np.zeros(self.action_shape, dtype=np.float32)


class TwoStepEnvironment:
    observation_shape = FixedAgent.observation_shape
    action_shape = FixedAgent.action_shape

    def __init__(self, report_success=False):
        self.resets = 0
        self.total_steps = 0
        self.report_success = report_success
        self.observation = np.zeros(self.observation_shape, dtype=np.uint8)
        self.closed = False

    def reset(self):
        self.resets += 1
        self.episode_steps = 0
        return TimeStep(self.observation)

    def step(self, action):
        self.total_steps += 1
        self.episode_steps += 1
        done = self.episode_steps == 2
        success = None
        if self.report_success:
            # Success occurs before termination and must survive the next step.
            success = self.resets % 2 == 1 and self.episode_steps == 1
        return TimeStep(self.observation, float(self.episode_steps), done, success)

    def close(self):
        self.closed = True

    def render_video(self, width, height):
        return np.zeros((height, width, 3), dtype=np.uint8)


class ScriptedEnvironment(TwoStepEnvironment):
    """Distinct, mutable pixels and chosen returns/successes for each episode."""

    def __init__(self, outcomes):
        super().__init__()
        self.outcomes = outcomes
        self.video_frame = None

    def paint(self):
        self.observation.fill(200)  # Historical stacked frames must not be recorded.
        self.observation[-3:] = self.resets * 10 + self.episode_steps

    def reset(self):
        super().reset()
        self.paint()
        success = None if self.outcomes[self.resets - 1][1] is None else False
        return TimeStep(self.observation, success=success)

    def step(self, action):
        super().step(action)
        self.paint()
        episode_return, successful = self.outcomes[self.resets - 1]
        success = None if successful is None else successful and self.episode_steps == 1
        return TimeStep(self.observation, episode_return / 2,
                        self.episode_steps == 2, success)

    def render_video(self, width, height):
        if self.video_frame is None or self.video_frame.shape != (height, width, 3):
            self.video_frame = np.empty((height, width, 3), dtype=np.uint8)
        # Distinguish native video renders from the policy pixels; reuse a buffer.
        self.video_frame.fill(50 + self.resets * 10 + self.episode_steps)
        return self.video_frame


class EvaluationTests(unittest.TestCase):
    def run_quietly(self, agent, environment, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return evaluate(agent, environment, **kwargs)

    def test_default_runs_ten_complete_episodes(self):
        environment = TwoStepEnvironment()
        result = self.run_quietly(FixedAgent(), environment)
        self.assertEqual(environment.resets, 10)
        self.assertEqual(environment.total_steps, 20)
        self.assertEqual(result['num_episodes'], 10)
        self.assertEqual([record['return'] for record in result['episodes']], [3.0] * 10)
        self.assertEqual([record['steps'] for record in result['episodes']], [2] * 10)
        self.assertEqual(result['return_mean'], 3.0)
        self.assertEqual(result['return_std'], 0.0)
        self.assertNotIn('success_rate', result)

    def test_success_is_accumulated_and_reset_between_episodes(self):
        result = self.run_quietly(FixedAgent(), TwoStepEnvironment(report_success=True))
        self.assertEqual(result['success_rate'], 0.5)
        self.assertEqual([record['success'] for record in result['episodes']],
                         [True, False] * 5)

    def test_main_saves_and_replaces_the_report_for_each_benchmark(self):
        for benchmark, task, normalized in (('dmc', 'dogwalk', 'dog_walk'),
                                             ('metaworld', 'handinsert', 'hand-insert'),
                                             ('adroit', 'pen', 'pen')):
            with self.subTest(benchmark=benchmark), TemporaryDirectory() as directory:
                root = Path(directory)
                weights_path = root / 'model.pt'
                weights_path.touch()
                output_path = root / 'results' / benchmark / (normalized + '.json')
                with patch.multiple(evaluation, PROJECT_ROOT=root, BENCHMARK=benchmark,
                                    TASK_NAME=task, WEIGHTS_PATH=Path('model.pt'),
                                    DEVICE='cpu', ENV_SEED=1000), \
                     patch.object(evaluation, 'load_agent', return_value=FixedAgent()), \
                     patch.object(evaluation, 'make_environment') as factory:
                    for episodes in (2, 1):
                        environment = TwoStepEnvironment(report_success=True)
                        factory.return_value = environment
                        output = io.StringIO()
                        with patch.object(evaluation, 'NUM_EPISODES', episodes), \
                             contextlib.redirect_stdout(output):
                            evaluation.main()
                        report = json.loads(output_path.read_text(encoding='utf-8'))
                        self.assertEqual(report['benchmark'], benchmark)
                        self.assertEqual(report['task'], normalized)
                        self.assertEqual(report['weights'], 'model.pt')
                        self.assertEqual(report['env_seed'], 1000)
                        self.assertEqual(report['num_episodes'], episodes)
                        self.assertEqual(len(report['episodes']), episodes)
                        self.assertEqual(report['return_mean'], 3.0)
                        self.assertEqual(report['success_rate'], 1.0 / episodes)
                        video_path = output_path.with_suffix('.mp4')
                        self.assertTrue(video_path.is_file())
                        self.assertGreater(video_path.stat().st_size, 0)
                        self.assertEqual(report['video']['path'],
                                         video_path.relative_to(root).as_posix())
                        self.assertEqual(report['video']['episode'], 1)
                        self.assertEqual(report['video']['width'], 300)
                        self.assertEqual(report['video']['height'], 300)
                        self.assertEqual(report['video']['selection'],
                                         'best_return' if benchmark == 'dmc' else 'success')
                        self.assertTrue(environment.closed)
                        self.assertIn(str(output_path), output.getvalue())
                        factory.assert_called_with(benchmark, normalized,
                                                   FixedAgent.observation_shape, seed=1000)

    def test_wrong_task_dimensions_fail_before_reset(self):
        environment = TwoStepEnvironment()
        environment.action_shape = (3,)
        with self.assertRaisesRegex(ValueError, 'Agent actions'):
            self.run_quietly(FixedAgent(), environment)
        self.assertEqual(environment.resets, 0)

    def test_zero_episodes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'At least one'):
            self.run_quietly(FixedAgent(), TwoStepEnvironment(), episodes=0)

    def test_video_saves_independent_renders_without_changing_policy_observations(self):
        outcomes = [(100.0, False), (5.0, True), (200.0, True)]
        baseline = self.run_quietly(FixedAgent(), ScriptedEnvironment(outcomes), episodes=3)
        environment = ScriptedEnvironment(outcomes)
        with TemporaryDirectory() as directory, patch.object(evaluation, 'save_video') as save:
            path = Path(directory) / 'success.mp4'
            result = self.run_quietly(FixedAgent(), environment, episodes=3, video_path=path)
            self.assertEqual(result['video']['episode'], 2)
            self.assertEqual(result['video']['return'], 5.0)
            self.assertTrue(result['video']['success'])
            self.assertEqual(environment.resets, 3)
            self.assertEqual(environment.total_steps, 6)
            save.assert_called_once()
            actual_path, frames, fps = save.call_args.args
            self.assertEqual(actual_path, path)
            self.assertEqual(fps, 25)
            self.assertEqual(len(frames), 3)
            for frame, value in zip(frames, (70, 71, 72)):
                self.assertEqual(frame.shape, (300, 300, 3))
                self.assertEqual(frame.dtype, np.uint8)
                np.testing.assert_array_equal(frame, np.full((300, 300, 3), value, dtype=np.uint8))
            self.assertEqual({key: value for key, value in result.items() if key != 'video'},
                             baseline)

    def test_video_saves_highest_return_including_negative_returns_and_ties(self):
        outcomes = [(-4.0, None), (-2.0, None), (-2.0, None), (-3.0, None)]
        with TemporaryDirectory() as directory, patch.object(evaluation, 'save_video') as save:
            result = self.run_quietly(
                FixedAgent(), ScriptedEnvironment(outcomes), episodes=4,
                video_path=Path(directory) / 'best.mp4', video_selection='best_return')
            self.assertEqual(result['video']['episode'], 2)
            self.assertEqual(result['video']['return'], -2.0)
            self.assertNotIn('success', result['video'])
            self.assertTrue(np.all(save.call_args.args[1][0] == 70))

    def test_video_size_can_change_independently_of_policy_size(self):
        with TemporaryDirectory() as directory, patch.object(evaluation, 'save_video') as save:
            result = self.run_quietly(
                FixedAgent(), ScriptedEnvironment([(10.0, True)]), episodes=1,
                video_path=Path(directory) / 'video.mp4', video_size=320)
            self.assertEqual(result['video']['width'], 320)
            self.assertEqual(result['video']['height'], 320)
            self.assertTrue(all(frame.shape == (320, 320, 3)
                                for frame in save.call_args.args[1]))

    def test_wrong_video_render_size_is_rejected(self):
        environment = TwoStepEnvironment()
        with patch.object(environment, 'render_video',
                          return_value=np.zeros((84, 84, 3), dtype=np.uint8)):
            with self.assertRaisesRegex(ValueError, 'Expected uint8 RGB video frame'):
                self.run_quietly(FixedAgent(), environment, video_path='video.mp4')

    def test_video_is_absent_and_old_video_removed_if_all_episodes_fail(self):
        with TemporaryDirectory() as directory, patch.object(evaluation, 'save_video') as save:
            path = Path(directory) / 'success.mp4'
            path.write_bytes(b'previous evaluation')
            result = self.run_quietly(
                FixedAgent(), ScriptedEnvironment([(10.0, False), (20.0, False)]),
                episodes=2, video_path=path)
            self.assertIsNone(result['video'])
            self.assertEqual(result['success_rate'], 0.0)
            self.assertFalse(path.exists())
            save.assert_not_called()

    def test_invalid_video_settings_fail_before_reset(self):
        for settings in ({'video_fps': 0}, {'video_fps': float('nan')},
                         {'video_size': 0}, {'video_size': 301}, {'video_size': 1.5},
                         {'video_selection': 'unknown'}):
            with self.subTest(settings=settings):
                environment = TwoStepEnvironment()
                with self.assertRaises(ValueError):
                    self.run_quietly(FixedAgent(), environment, video_path='video.mp4', **settings)
                self.assertEqual(environment.resets, 0)

    @unittest.skipUnless(shutil.which('ffprobe') and shutil.which('ffmpeg'),
                         'ffmpeg and ffprobe are needed to verify real MP4 encoding')
    def test_saved_video_is_h264_with_the_expected_frame_count_and_fps(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'episode.mp4'
            frames = [np.full((300, 300, 3), value, dtype=np.uint8) for value in (0, 100, 200)]
            evaluation.save_video(path, frames, 20)
            probe = subprocess.run(
                ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                 '-show_entries', 'stream=codec_name,width,height,nb_frames,r_frame_rate',
                 '-of', 'json', str(path)], check=True, stdout=subprocess.PIPE, text=True,
                env={key: value for key, value in os.environ.items() if key != 'LD_LIBRARY_PATH'})
            stream = json.loads(probe.stdout)['streams'][0]
            self.assertEqual(stream['codec_name'], 'h264')
            self.assertEqual((stream['width'], stream['height']), (300, 300))
            self.assertEqual(stream['nb_frames'], '3')
            self.assertEqual(stream['r_frame_rate'], '20/1')

    def test_optional_benchmark_has_an_explicit_extension_error(self):
        with patch.dict('envs.BENCHMARKS', {'future': 'envs.future_benchmark'}):
            with self.assertRaisesRegex(NotImplementedError, 'not connected yet'):
                make_environment('future', 'task', (9, 84, 84))

    def test_task_aliases(self):
        self.assertEqual(normalize_task('dmc', 'dogwalk'), 'dog_walk')
        self.assertEqual(normalize_task('dmc', 'humanoidwalk'), 'humanoid_walk')
        self.assertEqual(normalize_task('metaworld', 'hand-insert'), 'hand-insert')
        self.assertEqual(normalize_task('metaworld', 'handinsert'), 'hand-insert')
        self.assertEqual(normalize_task('metaworld', 'hand_insert'), 'hand-insert')
        self.assertEqual(normalize_task('adroit', 'hammer-v0'), 'hammer')


if __name__ == '__main__':
    unittest.main()
