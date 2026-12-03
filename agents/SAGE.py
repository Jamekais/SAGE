"""SAGE with a state-based teacher and a pixel-based student."""

import itertools

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import utils
from utils import RandomShiftsAug

_OBS_AUGMENTATION_PAD = 4
_ACTION_ENCODER_HIDDEN_DIM = 64
_DEFAULT_ACTION_EMBEDDING_SCALE = 1.25
_STATE_ENCODER_OUTPUT_SCALE = 1.5

_SNAPSHOT_FIELD_RENAMES = {
    "SAT": "state_auxiliary_task",
    "OAT": "obs_auxiliary_task",
    "SAT_opt": "state_auxiliary_opt",
    "OAT_opt": "obs_auxiliary_opt",
    "aug": "obs_augmentation",
    "num_expl_steps": "num_exploration_steps",
    "multi_step": "num_td_steps",
    "nce": "use_contrastive_loss",
    "alpha_schedule": "teacher_action_schedule",
    "beta_schedule": "value_distillation_schedule",
    "critic_target_tau": "target_update_tau",
}


class DynamicModel(nn.Module):
    """Predict a diagonal Gaussian over the next latent representation."""

    def __init__(
        self, feature_dim, action_dim, hidden_dim, max_sigma=1e1, min_sigma=1e-4
    ):
        super().__init__()
        self.log_std_min = np.log(min_sigma)
        self.log_std_max = np.log(max_sigma)
        self.trunk = nn.Sequential(
            nn.Linear(feature_dim + action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2 * feature_dim),
        )
        self.apply(utils.weight_init)

    def forward(self, latent, action_embedding):
        model_input = torch.concat([latent, action_embedding], dim=-1)
        mean, log_std = self.trunk(model_input).chunk(2, dim=-1)
        log_std = torch.tanh(log_std)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (
            log_std + 1
        )
        stddev = log_std.exp()
        return mean, stddev


class StateAuxiliaryTask(nn.Module):
    """Predict rewards and latent transitions from simulator state."""

    def __init__(
        self,
        state_repr_dim,
        feature_dim,
        action_embedding_dim,
        hidden_dim,
        state_act_encoder,
        state_encoder,
    ):
        super().__init__()
        self.state_encoder = state_encoder
        self.state_act_encoder = state_act_encoder

        self.proj_state = nn.Sequential(
            nn.Linear(state_repr_dim, feature_dim), nn.LayerNorm(feature_dim), nn.Tanh()
        )
        self.reward_model = nn.Sequential(
            nn.Linear(feature_dim + action_embedding_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.dynamic_model = DynamicModel(feature_dim, action_embedding_dim, hidden_dim)
        self.apply(utils.weight_init)


class ObsAuxiliaryTask(nn.Module):
    """Model rewards and latent transitions and align pixels with state."""

    def __init__(
        self,
        repr_dim,
        feature_dim,
        action_embedding_dim,
        hidden_dim,
        obs_action_encoder,
        obs_encoder,
    ):
        super().__init__()

        self.obs_encoder = obs_encoder
        self.obs_act_encoder = obs_action_encoder
        self.proj_obs = nn.Sequential(
            nn.Linear(repr_dim, feature_dim), nn.LayerNorm(feature_dim), nn.Tanh()
        )

        self.reward_model = nn.Sequential(
            nn.Linear(feature_dim + action_embedding_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

        self.dynamic_model = DynamicModel(feature_dim, action_embedding_dim, hidden_dim)
        # W is the bilinear similarity matrix and its serialized parameter key.
        self.W = nn.Parameter(torch.rand(feature_dim, feature_dim))

        self.apply(utils.weight_init)

    def compute_nce_loss(self, obs_latent, state_latent):
        """Use matching observations and states as in-batch positives."""
        logits = obs_latent @ (self.W @ state_latent.T)
        logits = logits - torch.max(logits, 1)[0][:, None]
        labels = torch.arange(logits.shape[0]).long().to(logits.device)
        return F.cross_entropy(logits, labels)


class Actor(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim):
        super().__init__()

        self.trunk = nn.Sequential(
            nn.Linear(repr_dim, feature_dim), nn.LayerNorm(feature_dim), nn.Tanh()
        )
        self.policy = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_shape[0]),
        )
        self.apply(utils.weight_init)

    def forward(self, obs, std):
        features = self.trunk(obs)
        mu = self.policy(features)
        mu = torch.tanh(mu)
        std = torch.ones_like(mu) * std
        dist = utils.TruncatedNormal(mu, std)
        return dist


class Critic(nn.Module):
    def __init__(self, repr_dim, action_embedding_dim, feature_dim, hidden_dim):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(repr_dim, feature_dim), nn.LayerNorm(feature_dim), nn.Tanh()
        )
        # Q1 and Q2 are the serialized names of the two value heads.
        self.Q1 = nn.Sequential(
            nn.Linear(feature_dim + action_embedding_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.Q2 = nn.Sequential(
            nn.Linear(feature_dim + action_embedding_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.apply(utils.weight_init)

    def forward(self, obs, action, action_encoder=None):
        if action_encoder is not None:
            action = action_encoder(action)
        obs_features = self.trunk(obs)
        critic_input = torch.cat([obs_features, action], dim=-1)
        q1 = self.Q1(critic_input)
        q2 = self.Q2(critic_input)
        return q1, q2


class StateEncoder(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.state_en_dim = int(_STATE_ENCODER_OUTPUT_SCALE * state_dim)
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, 2 * state_dim),
            nn.ReLU(inplace=True),
            nn.Linear(2 * state_dim, 2 * state_dim),
            nn.ReLU(inplace=True),
            nn.Linear(2 * state_dim, self.state_en_dim),
        )
        self.apply(utils.weight_init)

    def forward(self, state):
        return self.mlp(state)


class ObsEncoder(nn.Module):
    def __init__(self, obs_shape):
        super().__init__()
        assert len(obs_shape) == 3
        self.convnet = nn.Sequential(
            nn.Conv2d(obs_shape[0], 32, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            self.repr_dim = self.convnet(torch.zeros(1, *obs_shape)).shape[1]

        self.apply(utils.weight_init)

    def forward(self, obs):
        obs = obs / 255.0 - 0.5
        return self.convnet(obs)


class ActionEncoder(nn.Module):
    def __init__(self, action_dim, latent_action_dim):
        super().__init__()
        self.action_tokenizer = nn.Sequential(
            nn.Linear(action_dim, _ACTION_ENCODER_HIDDEN_DIM),
            nn.Tanh(),
            nn.Linear(_ACTION_ENCODER_HIDDEN_DIM, latent_action_dim),
        )
        self.apply(utils.weight_init)

    def forward(self, action):
        return self.action_tokenizer(action)


class SAGEAgent:
    """Train the visual student with guidance from a privileged state teacher."""

    def __init__(
        self,
        obs_shape,
        state_shape,
        action_shape,
        device,
        actor_lr,
        critic_lr,
        encoder_lr,
        feature_dim,
        hidden_dim,
        critic_target_tau,
        num_expl_steps,
        update_every_steps,
        stddev_schedule,
        beta_schedule,
        alpha_schedule,
        stddev_clip,
        latent_a_dim,
        discount,
        batch_size,
        multi_step,
        nce,
    ):

        self.device = device
        self.target_update_tau = critic_target_tau
        self.update_every_steps = update_every_steps
        self.num_exploration_steps = num_expl_steps
        self.stddev_clip = stddev_clip
        self.discount = discount
        self.batch_size = batch_size
        self.num_td_steps = multi_step
        self.use_contrastive_loss = nce
        self.stddev_schedule = stddev_schedule
        self.value_distillation_schedule = beta_schedule
        self.teacher_action_schedule = alpha_schedule

        self.action_dim = action_shape[0]
        self.state_dim = state_shape[0]
        action_embedding_dim = latent_a_dim
        if action_embedding_dim == "none":
            action_embedding_dim = (
                int(self.action_dim * _DEFAULT_ACTION_EMBEDDING_SCALE) + 1
            )

        # The teacher consumes simulator state and learns from TD targets.
        self.state_action_encoder = ActionEncoder(
            self.action_dim, action_embedding_dim
        ).to(device)
        self.state_encoder = StateEncoder(self.state_dim).to(device)
        state_repr_dim = self.state_encoder.state_en_dim
        self.state_actor = Actor(
            state_repr_dim, action_shape, feature_dim, hidden_dim
        ).to(device)
        self.state_actor_target = Actor(
            state_repr_dim, action_shape, feature_dim, hidden_dim
        ).to(device)
        self.state_actor_target.load_state_dict(self.state_actor.state_dict())

        self.state_critic = Critic(
            state_repr_dim, action_embedding_dim, feature_dim, hidden_dim
        ).to(device)
        self.state_critic_target = Critic(
            state_repr_dim, action_embedding_dim, feature_dim, hidden_dim
        ).to(device)
        self.state_critic_target.load_state_dict(self.state_critic.state_dict())

        self.obs_augmentation = RandomShiftsAug(_OBS_AUGMENTATION_PAD)

        self.state_auxiliary_task = StateAuxiliaryTask(
            state_repr_dim,
            feature_dim,
            action_embedding_dim,
            hidden_dim,
            self.state_action_encoder,
            self.state_encoder,
        ).to(device)

        self.state_actor_opt = torch.optim.Adam(
            self.state_actor.parameters(), lr=actor_lr
        )
        state_parameters = itertools.chain(
            self.state_encoder.parameters(),
            self.state_action_encoder.parameters(),
        )
        self.state_encoder_opt = torch.optim.Adam(state_parameters, lr=encoder_lr)
        self.state_critic_opt = torch.optim.Adam(
            self.state_critic.parameters(), lr=critic_lr
        )
        self.state_auxiliary_opt = torch.optim.Adam(
            self.state_auxiliary_task.parameters(), lr=encoder_lr
        )

        self.state_actor_target.train()
        self.state_critic_target.train()
        # The student consumes pixel observations.
        self.obs_action_encoder = ActionEncoder(
            self.action_dim, action_embedding_dim
        ).to(device)
        self.obs_encoder = ObsEncoder(obs_shape).to(device)
        obs_repr_dim = self.obs_encoder.repr_dim

        self.obs_actor = Actor(obs_repr_dim, action_shape, feature_dim, hidden_dim).to(
            device
        )
        self.obs_critic = Critic(
            obs_repr_dim, action_embedding_dim, feature_dim, hidden_dim
        ).to(device)
        self.obs_critic_target = Critic(
            obs_repr_dim, action_embedding_dim, feature_dim, hidden_dim
        ).to(device)
        self.obs_critic_target.load_state_dict(self.obs_critic.state_dict())
        self.obs_auxiliary_task = ObsAuxiliaryTask(
            obs_repr_dim,
            feature_dim,
            action_embedding_dim,
            hidden_dim,
            self.obs_action_encoder,
            self.obs_encoder,
        ).to(device)

        self.obs_actor_opt = torch.optim.Adam(self.obs_actor.parameters(), lr=actor_lr)
        obs_parameters = itertools.chain(
            self.obs_encoder.parameters(),
            self.obs_action_encoder.parameters(),
        )
        self.obs_encoder_opt = torch.optim.Adam(obs_parameters, lr=encoder_lr)
        self.obs_critic_opt = torch.optim.Adam(
            self.obs_critic.parameters(), lr=critic_lr
        )
        self.obs_auxiliary_opt = torch.optim.Adam(
            self.obs_auxiliary_task.parameters(), lr=encoder_lr
        )
        self.obs_critic_target.train()
        self.train()

    def __setstate__(self, state):
        """Restore snapshots saved before the agent attributes were renamed."""
        for old_name, new_name in _SNAPSHOT_FIELD_RENAMES.items():
            if old_name in state:
                state.setdefault(new_name, state.pop(old_name))
        self.__dict__.update(state)

    def train(self, training=True):
        self.training = training
        self.state_encoder.train(training)
        self.state_actor.train(training)
        self.state_critic.train(training)
        self.state_auxiliary_task.train(training)

        self.obs_encoder.train(training)
        self.obs_actor.train(training)
        self.obs_critic.train(training)
        self.obs_auxiliary_task.train(training)

    @torch.no_grad()
    def act(self, obs, state, step, t0=False, eval_mode=False):
        """Use the student for evaluation and a scheduled mixture for training."""
        stddev = utils.schedule(self.stddev_schedule, step)
        if eval_mode:
            obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            obs = self.obs_encoder(obs.unsqueeze(0))
            dist = self.obs_actor(obs, stddev)
            action = dist.mean
            return action.cpu().numpy()[0]
        teacher_probability = utils.schedule(self.teacher_action_schedule, step)
        use_teacher = torch.rand(1, device=self.device).item() < teacher_probability
        if use_teacher:
            state_features = torch.as_tensor(state, device=self.device)
            state_features = self.state_encoder(state_features.unsqueeze(0))
            dist = self.state_actor(state_features, stddev)
            action = dist.sample(clip=self.stddev_clip)
        else:
            obs_features = torch.as_tensor(obs, device=self.device)
            obs_features = self.obs_encoder(obs_features.unsqueeze(0))
            dist = self.obs_actor(obs_features, stddev)
            action = dist.sample(clip=self.stddev_clip)
        if step < self.num_exploration_steps:
            action.uniform_(-1.0, 1.0)
        return action.cpu().numpy()[0]

    def update_critic(
        self, obs, state, action, reward, discount, next_obs, next_state, step
    ):
        """Update both critics and distill the teacher value into the student."""
        metrics = {}
        with torch.no_grad():
            stddev = utils.schedule(self.stddev_schedule, step)
            next_state_action = self.state_actor(next_state, stddev).sample(
                clip=self.stddev_clip
            )
            next_obs_action = self.obs_actor(next_obs, stddev).sample(
                clip=self.stddev_clip
            )

            next_state_q1, next_state_q2 = self.state_critic_target(
                next_state, next_state_action, self.state_action_encoder
            )
            next_obs_q1, next_obs_q2 = self.obs_critic_target(
                next_obs, next_obs_action, self.obs_action_encoder
            )

            state_td_target = reward + discount * torch.min(
                next_state_q1, next_state_q2
            )
            obs_td_target = reward + discount * torch.min(next_obs_q1, next_obs_q2)
            teacher_q_target = torch.min(
                *self.state_critic_target(state, action, self.state_action_encoder)
            )

        state_q1, state_q2 = self.state_critic(state, action, self.state_action_encoder)
        state_critic_loss = F.mse_loss(state_q1, state_td_target) + F.mse_loss(
            state_q2, state_td_target
        )

        self.state_encoder_opt.zero_grad(set_to_none=True)
        self.state_critic_opt.zero_grad(set_to_none=True)
        state_critic_loss.backward()
        self.state_critic_opt.step()
        self.state_encoder_opt.step()

        obs_q1, obs_q2 = self.obs_critic(obs, action, self.obs_action_encoder)
        obs_td_loss = F.mse_loss(obs_q1, obs_td_target) + F.mse_loss(
            obs_q2, obs_td_target
        )
        value_distillation_loss = F.mse_loss(obs_q1, teacher_q_target) + F.mse_loss(
            obs_q2, teacher_q_target
        )
        distillation_weight = utils.schedule(self.value_distillation_schedule, step)
        obs_critic_loss = (
            1 - distillation_weight
        ) * obs_td_loss + distillation_weight * value_distillation_loss

        self.obs_encoder_opt.zero_grad(set_to_none=True)
        self.obs_critic_opt.zero_grad(set_to_none=True)
        obs_critic_loss.backward()
        self.obs_critic_opt.step()
        self.obs_encoder_opt.step()

        metrics["critic_q1"] = obs_q1.mean().item()
        metrics["critic_q2"] = obs_q2.mean().item()
        metrics["critic_q3"] = state_q1.mean().item()
        metrics["critic_q4"] = state_q2.mean().item()
        metrics["obs_td_loss"] = obs_td_loss.item()
        metrics["teacher_td_loss"] = value_distillation_loss.item()
        metrics["state_critic_loss"] = state_critic_loss.item()
        return metrics

    def update_actor(self, obs, state, step):
        """Optimize the teacher policy and match its target mean in the student."""
        metrics = {}
        stddev = utils.schedule(self.stddev_schedule, step)
        state_action = self.state_actor(state, stddev).sample(clip=self.stddev_clip)
        state_q = torch.min(
            *self.state_critic(state, state_action, self.state_action_encoder)
        )
        state_actor_loss = -state_q.mean()
        self.state_actor_opt.zero_grad(set_to_none=True)
        state_actor_loss.backward()
        self.state_actor_opt.step()

        obs_dist = self.obs_actor(obs, stddev)
        with torch.no_grad():
            teacher_dist = self.state_actor_target(state, stddev)

        obs_actor_loss = F.mse_loss(obs_dist.mean, teacher_dist.mean)
        self.obs_actor_opt.zero_grad(set_to_none=True)
        obs_actor_loss.backward()
        self.obs_actor_opt.step()

        metrics["state_actor_loss"] = state_actor_loss.item()
        metrics["obs_actor_loss"] = obs_actor_loss.item()
        return metrics

    def update_auxiliary_task(self, obs, state, action, reward, next_obs, next_state):
        """Learn one-step reward and dynamics models and align the latents."""
        metrics = {}
        state_aux = self.state_auxiliary_task
        state_latent = state_aux.proj_state(state_aux.state_encoder(state))
        state_action_embedding = state_aux.state_act_encoder(action)
        state_reward_pred = state_aux.reward_model(
            torch.concat([state_latent, state_action_embedding], dim=-1)
        )
        state_reward_loss = F.mse_loss(state_reward_pred, reward)
        with torch.no_grad():
            next_state_latent = state_aux.proj_state(
                state_aux.state_encoder(next_state)
            )
        next_state_mean, next_state_std = state_aux.dynamic_model(
            state_latent, state_action_embedding
        )

        state_residual = (next_state_mean - next_state_latent.detach()) / next_state_std
        state_transition_loss = torch.mean(
            0.5 * state_residual.pow(2) + torch.log(next_state_std)
        )

        self.state_auxiliary_opt.zero_grad()
        (state_transition_loss + state_reward_loss).backward()
        self.state_auxiliary_opt.step()

        obs_aux = self.obs_auxiliary_task
        obs_latent = obs_aux.proj_obs(
            obs_aux.obs_encoder(self.obs_augmentation(obs.float()))
        )
        obs_action_embedding = obs_aux.obs_act_encoder(action)

        if self.use_contrastive_loss:
            # Align both independently augmented views with the same teacher latent.
            nce_loss = obs_aux.compute_nce_loss(obs_latent, state_latent.detach())
            second_view_latent = obs_aux.proj_obs(
                obs_aux.obs_encoder(self.obs_augmentation(obs.float()))
            )
            second_view_nce_loss = obs_aux.compute_nce_loss(
                second_view_latent, state_latent.detach()
            )
        else:
            nce_loss = torch.tensor(0.0)
            second_view_nce_loss = torch.tensor(0.0)

        obs_reward_pred = obs_aux.reward_model(
            torch.concat([obs_latent, obs_action_embedding], dim=-1)
        )
        obs_reward_loss = F.mse_loss(obs_reward_pred, reward)
        with torch.no_grad():
            next_obs_latent = obs_aux.proj_obs(
                obs_aux.obs_encoder(self.obs_augmentation(next_obs.float()))
            )
        next_obs_mean, next_obs_std = obs_aux.dynamic_model(
            obs_latent, obs_action_embedding
        )

        obs_residual = (next_obs_mean - next_obs_latent.detach()) / next_obs_std
        obs_transition_loss = torch.mean(
            0.5 * obs_residual.pow(2) + torch.log(next_obs_std)
        )

        self.obs_auxiliary_opt.zero_grad()
        (
            nce_loss + second_view_nce_loss + obs_reward_loss + obs_transition_loss
        ).backward()
        self.obs_auxiliary_opt.step()

        metrics["state_transition_loss"] = state_transition_loss.item()
        metrics["obs_transition_loss"] = obs_transition_loss.item()
        metrics["state_reward_loss"] = state_reward_loss.item()
        metrics["nce_loss"] = nce_loss.item()
        metrics["curl_nce_loss"] = second_view_nce_loss.item()
        metrics["obs_reward_loss"] = obs_reward_loss.item()
        return metrics

    def update(self, replay_iter, step):
        """Use multi-step critic targets and one-step auxiliary targets."""
        metrics = {}
        if step % self.update_every_steps != 0:
            return metrics

        batch = next(replay_iter)
        obs_seq, action_seq, reward_seq, state_seq = utils.to_torch(batch, self.device)
        observation_axes = (self.batch_size, self.num_td_steps + 1)
        transition_axes = (self.batch_size, self.num_td_steps)
        assert obs_seq.ndim == 5 and obs_seq.shape[:2] == observation_axes
        assert state_seq.shape == (*observation_axes, self.state_dim)
        assert action_seq.shape == (*transition_axes, self.action_dim)
        assert reward_seq.shape == (*transition_axes, 1)

        # Move the time axis first so indexing selects an entire batch at one step.
        obs_seq = obs_seq.transpose(0, 1).to(torch.float32)
        state_seq = state_seq.transpose(0, 1).to(torch.float32)
        action_seq = action_seq.transpose(0, 1).to(torch.float32)
        reward_seq = reward_seq.transpose(0, 1).to(torch.float32)

        accumulated_reward = torch.zeros_like(reward_seq[0])
        accumulated_discount = torch.ones_like(reward_seq[0])
        for step_index in range(self.num_td_steps):
            accumulated_reward += accumulated_discount * reward_seq[step_index]
            accumulated_discount *= self.discount

        obs_features = self.obs_encoder(self.obs_augmentation(obs_seq[0]))
        state_features = self.state_encoder(state_seq[0])
        with torch.no_grad():
            bootstrap_obs_features = self.obs_encoder(
                self.obs_augmentation(obs_seq[-1])
            )
            bootstrap_state_features = self.state_encoder(state_seq[-1])
        metrics.update(
            self.update_critic(
                obs_features,
                state_features,
                action_seq[0],
                accumulated_reward,
                accumulated_discount,
                bootstrap_obs_features,
                bootstrap_state_features,
                step,
            )
        )
        metrics.update(
            self.update_actor(obs_features.detach(), state_features.detach(), step)
        )
        # Update both target critics and the target teacher actor.
        utils.soft_update_params(
            self.obs_critic, self.obs_critic_target, self.target_update_tau
        )
        utils.soft_update_params(
            self.state_critic, self.state_critic_target, self.target_update_tau
        )
        utils.soft_update_params(
            self.state_actor, self.state_actor_target, self.target_update_tau
        )
        metrics.update(
            self.update_auxiliary_task(
                obs_seq[0],
                state_seq[0],
                action_seq[0],
                reward_seq[0],
                obs_seq[1],
                state_seq[1],
            )
        )

        return metrics
