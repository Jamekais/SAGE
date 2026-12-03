"""Shared benchmark configuration and lazy evaluation entry points."""

from importlib import import_module

from .evaluation import EvaluationEnvironment, TimeStep


BENCHMARKS = {
    'dmc': 'envs.dmc',
    'metaworld': 'envs.mw',
    'adroit': 'envs.adroit',
}


def get_benchmark_name(cfg):
    """Read the benchmark name from current or legacy experiment configs."""
    benchmark = cfg.get("benchmark")
    if benchmark is None:
        benchmark = cfg.get("env_domin")
    return "adroit" if benchmark == "adorit" else benchmark


def normalize_task(benchmark, task):
    if benchmark == 'adroit' and task.endswith('-v0'):
        return task[:-3]
    if benchmark == 'metaworld':
        if task.endswith('-v3'):
            task = task[:-3]
        return {'handinsert': 'hand-insert', 'hand_insert': 'hand-insert'}.get(task, task)
    if benchmark == 'dmc':
        return {
            'humanoidstand': 'humanoid_stand',
            'humanoidwalk': 'humanoid_walk',
            'dogstand': 'dog_stand',
            'dogtrot': 'dog_trot',
            'dogwalk': 'dog_walk',
        }.get(task, task)
    return task


def make_environment(benchmark, task, observation_shape, seed=None):
    """Adapt the training environment without copying its preprocessing."""
    try:
        module_name = BENCHMARKS[benchmark]
    except KeyError as error:
        raise ValueError('Unknown benchmark: ' + benchmark) from error
    if len(observation_shape) != 3:
        raise ValueError('Expected stacked RGB observations in CHW format')
    channels, height, width = observation_shape
    if channels < 3 or channels % 3 or height < 1 or width < 1:
        raise ValueError('Expected stacked RGB observations in CHW format')
    task = normalize_task(benchmark, task)
    if benchmark == 'adroit':
        if task not in ('hammer', 'pen', 'door'):
            raise ValueError('Unknown Adroit task: ' + task)
        if (height, width) != (84, 84):
            raise ValueError('Adroit weights require stacked 84x84 RGB frames')
    try:
        adapter = import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name == module_name:
            raise NotImplementedError(
                '{} evaluation is not connected yet; add {}.make'.format(
                    benchmark, module_name)) from error
        raise
    if benchmark == 'adroit':
        environment = adapter.make(task, channels // 3, 2, seed, device='cpu')
    else:
        environment = adapter.make(task, channels // 3, 2, seed,
                                   image_width=width, image_height=height)
    return EvaluationEnvironment(environment, benchmark, task)
