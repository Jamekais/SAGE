"""Edit the settings below, then run: python evaluate.py."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

# Use the same model, environments and utilities as training, from any cwd.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np
import torch

from agents.SAGE import SAGEAgent
from envs import make_environment, normalize_task


# ==================== Edit these settings, then run ====================
PROJECT_ROOT = Path(__file__).resolve().parent
BENCHMARK = 'dmc'                 # Environment setup: docs/installation.md (repository root).
TASK_NAME = 'humanoid_run'         # Choose a weight filename in weights/<benchmark>/, without .pt.
WEIGHTS_PATH = PROJECT_ROOT / 'weights' / BENCHMARK / (normalize_task(BENCHMARK, TASK_NAME) + '.pt')
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
NUM_EPISODES = 20
ENV_SEED = 1000                   # Nonnegative seed for the initial-scene sequence; None to leave it unset.
IMAGE_SIZE = 84                   # Match the image size used to train the loaded weights.
SAVE_VIDEO = True                 # Record the first successful episode, or the best return for DMC.
VIDEO_FPS = 25
VIDEO_SIZE = 300                  # Render video separately without changing the model's IMAGE_SIZE.
# ================================================================


def load_agent(weights_path, device='cpu', image_size=None):
    """Build SAGE and strictly load every network, including legacy weight names."""
    exported = torch.load(Path(weights_path), map_location='cpu', weights_only=True)
    legacy_names = {'SAT': 'state_auxiliary_task', 'OAT': 'obs_auxiliary_task'}
    weights = {}
    for name, state_dict in exported.items():
        network_name = legacy_names.get(name, name)
        if network_name in weights:
            raise ValueError('Duplicate exported network: ' + network_name)
        weights[network_name] = state_dict
    input_channels = weights['obs_encoder']['convnet.0.weight'].shape[1]
    state_dim = weights['state_encoder']['mlp.0.weight'].shape[1]
    action_dim = weights['obs_actor']['policy.4.weight'].shape[0]
    feature_dim = weights['obs_actor']['trunk.0.weight'].shape[0]
    hidden_dim = weights['obs_actor']['policy.0.weight'].shape[0]
    latent_a_dim = weights['state_action_encoder']['action_tokenizer.2.weight'].shape[0]
    image_size = IMAGE_SIZE if image_size is None else image_size
    observation_shape = (input_channels, image_size, image_size)
    action_shape = (action_dim,)

    # Read network dimensions from the weights. Other arguments are evaluation
    # placeholders required by the original constructor, not the training
    # hyperparameters. Evaluation does not call update or load optimizer states.
    agent = SAGEAgent(
        obs_shape=observation_shape, state_shape=(state_dim,),
        action_shape=action_shape, device=device,
        feature_dim=feature_dim, hidden_dim=hidden_dim, latent_a_dim=latent_a_dim,
        actor_lr=0.0, critic_lr=0.0, encoder_lr=0.0,
        critic_target_tau=0.0, num_expl_steps=0, update_every_steps=1,
        stddev_schedule='0.1', beta_schedule='0.0', alpha_schedule='0.0',
        stddev_clip=0.0, discount=1.0, batch_size=1, multi_step=1,
        nce=True,
    )
    modules = {name: module for name, module in vars(agent).items()
               if isinstance(module, torch.nn.Module) and module.state_dict()}
    if weights.keys() != modules.keys():
        missing = sorted(modules.keys() - weights.keys())
        unexpected = sorted(weights.keys() - modules.keys())
        raise ValueError('Exported networks do not match SAGEAgent: '
                         'missing={}, unexpected={}'.format(missing, unexpected))
    for name, module in modules.items():
        module.load_state_dict(weights[name], strict=True)
        module.eval().requires_grad_(False)
    agent.train(False)
    agent.observation_shape = observation_shape
    agent.action_shape = action_shape
    return agent


def save_video(path, frames, fps):
    """Encode RGB frames as a playable H.264 MP4 and replace the previous video."""
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError('Saving evaluation videos requires ffmpeg with libx264 in PATH')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width, _ = frames[0].shape
    # The system encoder needs system libraries, while MuJoCo uses Conda's libs.
    encoding_environment = os.environ.copy()
    encoding_environment.pop('LD_LIBRARY_PATH', None)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / 'episode.mp4'
        try:
            subprocess.run(
                [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y',
                 '-f', 'rawvideo', '-pixel_format', 'rgb24',
                 '-video_size', '{}x{}'.format(width, height), '-framerate', str(fps),
                 '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-crf', '18',
                 '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-pix_fmt', 'yuv420p',
                 '-movflags', '+faststart', str(temporary)],
                input=b''.join(frame.tobytes() for frame in frames),
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=True,
                env=encoding_environment,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError('Video encoding failed: ' +
                               error.stderr.decode(errors='replace').strip()) from error
        temporary.replace(path)


def capture_video_frame(environment, size):
    """Render the current scene independently of the policy observation."""
    frame = np.asarray(environment.render_video(width=size, height=size))
    if frame.shape != (size, size, 3) or frame.dtype != np.uint8:
        raise ValueError('Expected uint8 RGB video frame {}, got {} {}'.format(
            (size, size, 3), frame.shape, frame.dtype))
    return frame.copy()


def evaluate(agent, environment, episodes=10, video_path=None, video_fps=25,
             video_selection='success', video_size=300):
    if agent.observation_shape != environment.observation_shape:
        raise ValueError('Agent and environment observation shapes differ')
    if agent.action_shape != environment.action_shape:
        raise ValueError('Agent actions {} do not match task actions {}'.format(
            agent.action_shape, environment.action_shape))
    if episodes < 1:
        raise ValueError('At least one evaluation episode is required')
    if video_path is not None:
        if video_selection not in ('success', 'best_return'):
            raise ValueError('Video selection must be success or best_return')
        if not np.isfinite(video_fps) or video_fps <= 0:
            raise ValueError('Video FPS must be positive and finite')
        if not isinstance(video_size, int) or video_size < 2 or video_size % 2:
            raise ValueError('Video size must be a positive even integer')

    records = []
    selected_record, selected_frames = None, None
    for episode in range(1, episodes + 1):
        time_step = environment.reset()
        recording = video_path is not None and (
            video_selection == 'best_return' or selected_record is None)
        frames = [capture_video_frame(environment, video_size)] if recording else None
        episode_return, steps = 0.0, 0
        success = time_step.success
        while not time_step.done:
            action = agent.act(time_step.observation, state=None, step=0, eval_mode=True)
            time_step = environment.step(action)
            if recording:
                frames.append(capture_video_frame(environment, video_size))
            episode_return += time_step.reward
            steps += 1
            if time_step.success is not None:
                success = bool(success or time_step.success)
        record = {'episode': episode, 'return': float(episode_return), 'steps': steps}
        if success is not None:
            record['success'] = bool(success)
        records.append(record)
        if recording:
            if video_selection == 'success':
                choose_episode = bool(success)
            else:
                choose_episode = selected_record is None or episode_return > selected_record['return']
            if choose_episode:
                selected_record, selected_frames = record, frames
        print('Episode {}/{}: return={:.3f}, steps={}'.format(
            episode, episodes, episode_return, steps), flush=True)

    returns = [record['return'] for record in records]
    result = {
        'episodes': records,
        'num_episodes': episodes,
        'return_mean': float(np.mean(returns)),
        'return_std': float(np.std(returns)),
        'steps_mean': float(np.mean([record['steps'] for record in records])),
    }
    successes = [record['success'] for record in records if 'success' in record]
    if len(successes) == episodes:
        result['success_rate'] = float(np.mean(successes))
    print('Mean return: {:.3f} +/- {:.3f} ({} episodes)'.format(
        result['return_mean'], result['return_std'], episodes), flush=True)
    if 'success_rate' in result:
        print('Success rate: {:.1%}'.format(result['success_rate']), flush=True)
    if video_path is not None:
        video_path = Path(video_path)
        result['video'] = None
        if selected_record is not None:
            save_video(video_path, selected_frames, video_fps)
            result['video'] = dict(selected_record, path=str(video_path.resolve()),
                                   fps=video_fps, selection=video_selection,
                                   width=video_size, height=video_size)
            print('Video saved to: {} (episode {}, return={:.3f})'.format(
                video_path, selected_record['episode'], selected_record['return']), flush=True)
        else:
            # A previous success must not appear to belong to this evaluation.
            video_path.unlink(missing_ok=True)
            print('No successful episode; no video saved.', flush=True)
    return result


def report_path(path):
    """Keep bundled artifact paths portable; retain absolute external paths."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def main():
    task = normalize_task(BENCHMARK, TASK_NAME)
    weights_path = Path(WEIGHTS_PATH).expanduser()
    if not weights_path.is_absolute():
        weights_path = PROJECT_ROOT / weights_path
    if not weights_path.is_file():
        raise FileNotFoundError('Weights not found: {}'.format(weights_path))

    torch.set_num_threads(1)
    agent = load_agent(weights_path, DEVICE)
    environment = make_environment(BENCHMARK, task, agent.observation_shape, seed=ENV_SEED)
    print('Benchmark: {} | Task: {} | Device: {}'.format(
        BENCHMARK, task, DEVICE), flush=True)
    print('Model: {}.{}'.format(type(agent).__module__, type(agent).__name__), flush=True)
    print('Weights: {}'.format(weights_path.resolve()), flush=True)
    print('Environment seed: {}'.format(ENV_SEED), flush=True)
    output_path = PROJECT_ROOT / 'results' / BENCHMARK / (task + '.json')
    video_path = output_path.with_suffix('.mp4') if SAVE_VIDEO else None
    try:
        result = evaluate(agent, environment, NUM_EPISODES, video_path=video_path,
                          video_fps=VIDEO_FPS, video_size=VIDEO_SIZE,
                          video_selection='best_return' if BENCHMARK == 'dmc' else 'success')
    finally:
        environment.close()
    if result.get('video') is not None:
        result['video']['path'] = report_path(result['video']['path'])
    result.update(benchmark=BENCHMARK, task=task, weights=report_path(weights_path),
                  env_seed=ENV_SEED)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print('Results saved to: {}'.format(output_path), flush=True)


if __name__ == '__main__':
    main()
