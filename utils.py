# Portions of this file are shared with DrM and DrQ-v2.
# Copyright (c) 2024 DrM authors
# Copyright (c) Facebook, Inc. and its affiliates.
# MIT license notices are in LICENSES/DrM-MIT.txt and LICENSES/DrQv2-MIT.txt.

import math
import random
import re
import time
from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import distributions as pyd
from torch.distributions.utils import _standard_normal


class LinearOutputHook:
    def __init__(self):
        self.outputs = []

    def __call__(self, module, module_in, module_out):
        self.outputs.append(module_out)


def cal_dormant_ratio(model, *inputs, percentage=0.025):
    hooks = []
    hook_handlers = []
    total_neurons = 0
    dormant_neurons = 0

    for _, module in model.named_modules():
        if isinstance(module, nn.Linear):
            hook = LinearOutputHook()
            hooks.append(hook)
            hook_handlers.append(module.register_forward_hook(hook))

    with torch.no_grad():
        model(*inputs)

    for module, hook in zip(
        (module for module in model.modules() if isinstance(module, nn.Linear)), hooks
    ):
        with torch.no_grad():
            for output_data in hook.outputs:
                mean_output = output_data.abs().mean(0)
                avg_neuron_output = mean_output.mean()
                dormant_indices = (
                    mean_output < avg_neuron_output * percentage
                ).nonzero(as_tuple=True)[0]
                total_neurons += module.weight.shape[0]
                dormant_neurons += len(dormant_indices)

    for hook in hooks:
        hook.outputs.clear()

    for hook_handler in hook_handlers:
        hook_handler.remove()

    return dormant_neurons / total_neurons


def perturb(net, optimizer, perturb_factor):
    linear_keys = [
        name for name, mod in net.named_modules() if isinstance(mod, torch.nn.Linear)
    ]
    new_net = deepcopy(net)
    new_net.apply(weight_init)

    for name, param in net.named_parameters():
        if any(key in name for key in linear_keys):
            noise = new_net.state_dict()[name] * (1 - perturb_factor)
            param.data = param.data * perturb_factor + noise
        else:
            param.data = net.state_dict()[name]
    optimizer.state = defaultdict(dict)
    return net, optimizer


def gaussian_kl(mean_p, log_std_p, mean_q, log_std_q):
    """
    KL[N(mean_p, std_p) || N(mean_q, std_q)]

    Args:
        mean_p:    [H, B, D]
        log_std_p: [H, B, D]
        mean_q:    [H, B, D]
        log_std_q: [H, B, D]

    Returns:
        kl: [H]
    """
    var_p = torch.exp(2.0 * log_std_p)
    var_q = torch.exp(2.0 * log_std_q)

    kl = (
        log_std_q - log_std_p + (var_p + (mean_p - mean_q).pow(2)) / (2.0 * var_q) - 0.5
    )
    # sum over feature/action dimension: [H, B, D] -> [H, B]
    kl = kl.sum(dim=-1)
    # mean over batch dimension: [H, B] -> [H]
    kl = kl.mean(dim=1)
    return kl


def tie_weights(src, trg):
    assert type(src) is type(trg)
    trg.weight = src.weight
    trg.bias = src.bias


def symlog(x):
    """
    Symmetric logarithmic function.
    """
    return torch.sign(x) * torch.log(1 + torch.abs(x))


def two_hot(x, num_bins, vmin, vmax, bin_size):
    """Converts a batch of scalars to soft two-hot encoded targets for discrete regression."""
    if num_bins == 0:
        return x
    elif num_bins == 1:
        return symlog(x)
    x = torch.clamp(symlog(x), vmin, vmax).squeeze(1)
    bin_idx = torch.floor((x - vmin) / bin_size)
    bin_offset = ((x - vmin) / bin_size - bin_idx).unsqueeze(-1)
    soft_two_hot = torch.zeros(x.shape[0], num_bins, device=x.device, dtype=x.dtype)
    bin_idx = bin_idx.long()
    soft_two_hot = soft_two_hot.scatter(1, bin_idx.unsqueeze(1), 1 - bin_offset)
    soft_two_hot = soft_two_hot.scatter(
        1, (bin_idx.unsqueeze(1) + 1) % num_bins, bin_offset
    )
    return soft_two_hot


def soft_ce(pred, target, num_bins, vmin, vmax, bin_size):
    """Computes the cross entropy loss between predictions and soft targets."""
    pred = F.log_softmax(pred, dim=-1)
    target = two_hot(target, num_bins, vmin, vmax, bin_size)
    return -(target * pred).sum(-1, keepdim=True)


def gumbel_softmax_sample(p, temperature=1.0, dim=0):
    """Sample categorical indices using Gumbel noise."""
    logits = p.log()
    gumbels = (
        -torch.empty_like(logits, memory_format=torch.legacy_contiguous_format)
        .exponential_()
        .log()
    )  # Standard Gumbel noise.
    gumbels = (logits + gumbels) / temperature  # Temperature-scaled perturbed logits.
    y_soft = gumbels.softmax(dim)
    return y_soft.argmax(-1)


class RunningScale(nn.Module):
    """Running trimmed scale estimator."""

    def __init__(self, tau=0.01, device="cpu"):
        super().__init__()
        self.tau = tau
        self.value = torch.ones(1, dtype=torch.float32).to(device)
        self._percentiles = torch.tensor([5, 95], dtype=torch.float32).to(device)

    def state_dict(self):
        return dict(value=self.value, percentiles=self._percentiles)

    def load_state_dict(self, state_dict):
        self.value.copy_(state_dict["value"])
        self._percentiles.copy_(state_dict["percentiles"])

    def _positions(self, x_shape):
        positions = self._percentiles * (x_shape - 1) / 100
        floored = torch.floor(positions)
        ceiled = floored + 1
        ceiled = torch.where(ceiled > x_shape - 1, x_shape - 1, ceiled)
        weight_ceiled = positions - floored
        weight_floored = 1.0 - weight_ceiled
        return (
            floored.long(),
            ceiled.long(),
            weight_floored.unsqueeze(1),
            weight_ceiled.unsqueeze(1),
        )

    def _percentile(self, x):
        x_dtype, x_shape = x.dtype, x.shape
        x = x.flatten(1, x.ndim - 1)
        in_sorted = torch.sort(x, dim=0).values
        floored, ceiled, weight_floored, weight_ceiled = self._positions(x.shape[0])
        d0 = in_sorted[floored] * weight_floored
        d1 = in_sorted[ceiled] * weight_ceiled
        return (d0 + d1).reshape(-1, *x_shape[1:]).to(x_dtype)

    def update(self, x):
        percentiles = self._percentile(x.detach())
        value = torch.clamp(percentiles[1] - percentiles[0], min=1.0)
        self.value.data.lerp_(value, self.tau)

    def forward(self, x, update=False):
        if update:
            self.update(x)
        return x / self.value

    def __repr__(self):
        return f"RunningScale(S: {self.value})"


def symexp(x):
    """
    Symmetric exponential function.
    """
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


def two_hot_inv(x, num_bins, vmin, vmax):
    """Converts a batch of soft two-hot encoded vectors to scalars."""
    if num_bins == 0:
        return x
    elif num_bins == 1:
        return symexp(x)
    dreg_bins = torch.linspace(vmin, vmax, num_bins, device=x.device, dtype=x.dtype)
    x = F.softmax(x, dim=-1)
    x = torch.sum(x * dreg_bins, dim=-1, keepdim=True)
    return symexp(x)


def squash(mu, pi, log_pi):
    """Apply squashing function."""
    mu = torch.tanh(mu)
    if pi is not None:
        pi = torch.tanh(pi)
    if log_pi is not None:
        squashed_pi = torch.log(F.relu(1 - pi.pow(2)) + 1e-6)
        log_pi = log_pi - squashed_pi.sum(-1, keepdim=True)
    return mu, pi, log_pi


def gaussian_logprob(eps, log_std):
    """Compute Gaussian log probability."""
    residual = -0.5 * eps.pow(2) - log_std
    log_prob = residual - 0.9189385175704956
    return log_prob.sum(-1, keepdim=True)


def log_std(x, low, dif):
    return low + 0.5 * dif * (torch.tanh(x) + 1)


class RandomShiftsAug(nn.Module):
    def __init__(self, pad):
        super().__init__()
        self.pad = pad

    def forward(self, x):
        n, c, h, w = x.shape
        assert h == w
        padding = tuple([self.pad] * 4)
        x = F.pad(x, padding, "replicate")
        eps = 1.0 / (h + 2 * self.pad)
        arange = torch.linspace(
            -1.0 + eps, 1.0 - eps, h + 2 * self.pad, device=x.device, dtype=x.dtype
        )[:h]
        arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(n, 1, 1, 1)
        shift = torch.randint(
            0, 2 * self.pad + 1, size=(n, 1, 1, 2), device=x.device, dtype=x.dtype
        )
        shift *= 2.0 / (h + 2 * self.pad)
        grid = base_grid + shift
        return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


class MetaWorldDiscountSchedule:
    def __init__(
        self,
        num_repeats=2,
        base_discount=0.997,
        decay1=0.02,
        decay2=0.007,
        temp_1=500000,
        temp_2=1600000,
        nstep=3,
        nstep_alpha=7,
        nstep_temp=1000000,
    ):
        self._num_repeats = num_repeats
        self._base_discount = base_discount
        self._temp_1 = temp_1
        self._temp_2 = temp_2
        self._decay_1 = decay1
        self._decay_2 = decay2
        self._nstep = nstep
        self._nstep_alpha = nstep_alpha
        self._nstep_temp = nstep_temp

    def discount(self, global_step):
        global_frame = global_step * self._num_repeats
        decay1 = self._decay_1 * math.exp(-global_frame / self._temp_1)
        decay2 = self._decay_2 * math.exp(-global_frame / self._temp_2)
        return self._base_discount - decay1 - decay2

    def nstep(self, global_step):
        global_frame = global_step * self._num_repeats
        return math.floor(
            self._nstep + self._nstep_alpha * math.exp(-global_frame / self._nstep_temp)
        )


mw_discount_step = MetaWorldDiscountSchedule


class EvalMode:
    def __init__(self, *models):
        self.models = models

    def __enter__(self):
        self.prev_states = []
        for model in self.models:
            self.prev_states.append(model.training)
            model.train(False)

    def __exit__(self, *args):
        for model, state in zip(self.models, self.prev_states):
            model.train(state)
        return False


eval_mode = EvalMode


def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


@torch.no_grad()
def soft_update_params(net, target_net, tau):
    for param, target_param in zip(net.parameters(), target_net.parameters()):
        target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)


def expectile_loss(diff, expectile=0.8):
    weight = torch.where(diff > 0, expectile, (1 - expectile))
    return weight * (diff**2)


def to_torch(xs, device):
    return tuple(torch.as_tensor(x, device=device) for x in xs)


def encode_multiple(encoder, xs, detach_lst):
    length = [x.shape[0] for x in xs]
    xs, xs_lst = torch.cat(xs, dim=0), []
    xs = encoder(xs)
    start = 0
    for i in range(len(detach_lst)):
        x = xs[start : start + length[i], :]
        if detach_lst[i]:
            x = x.detach()
        xs_lst.append(x)
        start += length[i]
    return xs_lst


def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        if hasattr(m.bias, "data"):
            m.bias.data.fill_(0.0)
    elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        gain = nn.init.calculate_gain("relu")
        nn.init.orthogonal_(m.weight.data, gain)
        if hasattr(m.bias, "data"):
            m.bias.data.fill_(0.0)


class Until:
    def __init__(self, until, action_repeat=1):
        self._until = until
        self._action_repeat = action_repeat

    def __call__(self, step):
        if self._until is None:
            return True
        until = self._until // self._action_repeat
        return step < until


class Every:
    def __init__(self, every, action_repeat=1):
        self._every = every
        self._action_repeat = action_repeat

    def __call__(self, step):
        if self._every is None:
            return False
        every = self._every // self._action_repeat
        if step % every == 0:
            return True
        return False


class Timer:
    def __init__(self):
        self._start_time = time.time()
        self._last_time = time.time()

    def reset(self):
        elapsed_time = time.time() - self._last_time
        self._last_time = time.time()
        total_time = time.time() - self._start_time
        return elapsed_time, total_time

    def total_time(self):
        return time.time() - self._start_time


class TruncatedNormal(pyd.Normal):
    def __init__(self, loc, scale, low=-1.0, high=1.0, eps=1e-6):
        super().__init__(loc, scale, validate_args=False)
        self.low = low
        self.high = high
        self.eps = eps

    def _clamp(self, x):
        clamped_x = torch.clamp(x, self.low + self.eps, self.high - self.eps)
        x = x - x.detach() + clamped_x.detach()
        return x

    def sample(self, clip=None, sample_shape=torch.Size()):
        shape = self._extended_shape(sample_shape)
        eps = _standard_normal(shape, dtype=self.loc.dtype, device=self.loc.device)
        eps *= self.scale
        if clip is not None:
            eps = torch.clamp(eps, -clip, clip)
        x = self.loc + eps
        return self._clamp(x)


def schedule(schedule_spec, step):
    try:
        return float(schedule_spec)
    except ValueError:
        match = re.match(r"linear\((.+),(.+),(.+)\)", schedule_spec)
        if match:
            init, final, duration = [float(g) for g in match.groups()]
            mix = np.clip(step / duration, 0.0, 1.0)
            return (1.0 - mix) * init + mix * final
        match = re.match(r"step_linear\((.+),(.+),(.+),(.+),(.+)\)", schedule_spec)
        if match:
            init, final1, duration1, final2, duration2 = [
                float(g) for g in match.groups()
            ]
            if step <= duration1:
                mix = np.clip(step / duration1, 0.0, 1.0)
                return (1.0 - mix) * init + mix * final1
            else:
                mix = np.clip((step - duration1) / duration2, 0.0, 1.0)
                return (1.0 - mix) * final1 + mix * final2
    raise NotImplementedError(schedule_spec)
