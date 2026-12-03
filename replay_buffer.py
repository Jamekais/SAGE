# Portions of this file are shared with DrM.
# Copyright (c) 2024 DrM authors
# The upstream MIT license is in LICENSES/DrM-MIT.txt.

"""Store complete episodes and sample multi-step transitions for training."""

import datetime
import io
import random
import traceback
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import IterableDataset

_FETCH_INTERVAL_SAMPLES = 1000
_EPISODE_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%S"


def episode_len(episode):
    """Count transitions, excluding the initial reset record."""
    return next(iter(episode.values())).shape[0] - 1


def save_episode(episode, episode_path):
    with io.BytesIO() as buffer:
        np.savez_compressed(buffer, **episode)
        buffer.seek(0)
        with episode_path.open("wb") as episode_file:
            episode_file.write(buffer.read())


def load_episode(episode_path):
    with episode_path.open("rb") as episode_file:
        stored_episode = np.load(episode_file)
        return {key: stored_episode[key] for key in stored_episode.keys()}


class ReplayBufferStorage:
    """Write complete episodes to the replay directory."""

    def __init__(self, data_specs, replay_dir):
        self._data_specs = data_specs
        self._replay_dir = replay_dir
        replay_dir.mkdir(exist_ok=True)
        self._current_episode = defaultdict(list)
        self._preload()

    def __len__(self):
        return self._num_transitions

    def add(self, time_step):
        for spec in self._data_specs:
            value = time_step[spec.name]
            if np.isscalar(value):
                value = np.full(spec.shape, value, spec.dtype)
            assert spec.shape == value.shape and spec.dtype == value.dtype
            self._current_episode[spec.name].append(value)
        if time_step.last():
            episode = dict()
            for spec in self._data_specs:
                value = self._current_episode[spec.name]
                episode[spec.name] = np.array(value, spec.dtype)
            self._current_episode = defaultdict(list)
            self._store_episode(episode)

    def _preload(self):
        self._num_episodes = 0
        self._num_transitions = 0
        for episode_path in self._replay_dir.glob("*.npz"):
            _, _, num_transitions = episode_path.stem.split("_")
            self._num_episodes += 1
            self._num_transitions += int(num_transitions)

    def _store_episode(self, episode):
        episode_index = self._num_episodes
        num_transitions = episode_len(episode)
        self._num_episodes += 1
        self._num_transitions += num_transitions
        timestamp = datetime.datetime.now().strftime(_EPISODE_TIMESTAMP_FORMAT)
        episode_filename = f"{timestamp}_{episode_index}_{num_transitions}.npz"
        save_episode(episode, self._replay_dir / episode_filename)


class ReplayBuffer(IterableDataset):
    """Load replay episodes and sample fixed-length windows within them."""

    def __init__(
        self,
        replay_dir,
        max_size,
        num_workers,
        multistep,
        discount,
        fetch_every,
        save_snapshot,
    ):
        self._replay_dir = replay_dir
        self._size = 0
        self._max_size = max_size
        self._num_workers = max(1, num_workers)
        self._episode_paths = []
        self._episodes = dict()
        self._discount = np.array([discount], dtype=np.float32)
        self._fetch_every = fetch_every
        self._samples_since_last_fetch = fetch_every
        self._save_snapshot = save_snapshot
        self._num_steps = multistep
        print("Loading Data into CPU Memory")
        self._preload()

    def update_discount(self, new_discount):
        self._discount = np.array([new_discount], dtype=np.float32)

    def update_nstep(self, new_nstep):
        self._num_steps = new_nstep

    def _sample_episode(self):
        episode_path = random.choice(self._episode_paths)
        return self._episodes[episode_path]

    def _store_episode(self, episode_path):
        try:
            episode = load_episode(episode_path)
        except Exception:
            return False
        num_transitions = episode_len(episode)
        while num_transitions + self._size > self._max_size:
            oldest_episode_path = self._episode_paths.pop(0)
            oldest_episode = self._episodes.pop(oldest_episode_path)
            self._size -= episode_len(oldest_episode)
            oldest_episode_path.unlink(missing_ok=True)
        self._episode_paths.append(episode_path)
        self._episode_paths.sort()
        self._episodes[episode_path] = episode
        self._size += num_transitions

        if not self._save_snapshot:
            episode_path.unlink(missing_ok=True)
        return True

    def _try_fetch(self):
        if self._samples_since_last_fetch < self._fetch_every:
            return
        self._samples_since_last_fetch = 0
        worker_info = torch.utils.data.get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id
        episode_paths = sorted(self._replay_dir.glob("*.npz"), reverse=True)
        fetched_transitions = 0
        for episode_path in episode_paths:
            episode_index, num_transitions = [
                int(x) for x in episode_path.stem.split("_")[1:]
            ]
            if episode_index % self._num_workers != worker_id:
                continue
            if episode_path in self._episodes:
                break
            if fetched_transitions + num_transitions > self._max_size:
                break
            fetched_transitions += num_transitions
            if not self._store_episode(episode_path):
                break

    def _preload(self):
        episode_paths = sorted(self._replay_dir.glob("*.npz"), reverse=True)
        for episode_path in episode_paths:
            self._store_episode(episode_path)

    def _sample(self):
        """Return N actions and rewards with N+1 observations and states."""
        try:
            self._try_fetch()
        except Exception:
            traceback.print_exc()
        self._samples_since_last_fetch += 1
        episode = self._sample_episode()
        # Actions and rewards start after the initial reset record.
        first_action_index = (
            np.random.randint(0, episode_len(episode) - self._num_steps + 1) + 1
        )

        action_seq = np.stack(
            [
                episode["action"][first_action_index + step_offset]
                for step_offset in range(self._num_steps)
            ],
            axis=0,
        )
        obs_seq = np.stack(
            [
                episode["observation"][first_action_index + step_offset - 1]
                for step_offset in range(self._num_steps + 1)
            ],
            axis=0,
        )
        state_seq = np.stack(
            [
                episode["state"][first_action_index + step_offset - 1]
                for step_offset in range(self._num_steps + 1)
            ],
            axis=0,
        )
        reward_seq = np.stack(
            [
                episode["reward"][first_action_index + step_offset]
                for step_offset in range(self._num_steps)
            ],
            axis=0,
        )
        return (obs_seq, action_seq, reward_seq, state_seq)

    def __iter__(self):
        while True:
            yield self._sample()


def _worker_init_fn(worker_id):
    seed = np.random.get_state()[1][0] + worker_id
    np.random.seed(seed)
    random.seed(seed)


def make_replay_loader(
    replay_dir, max_size, batch_size, num_workers, save_snapshot, multistep, discount
):
    max_size_per_worker = max_size // max(1, num_workers)

    replay_buffer = ReplayBuffer(
        replay_dir,
        max_size_per_worker,
        num_workers,
        multistep,
        discount,
        fetch_every=_FETCH_INTERVAL_SAMPLES,
        save_snapshot=save_snapshot,
    )

    loader = torch.utils.data.DataLoader(
        replay_buffer,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn,
    )
    return replay_buffer, loader
