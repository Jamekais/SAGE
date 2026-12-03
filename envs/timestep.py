from typing import Any, NamedTuple

from dm_env import StepType


class ExtendedTimeStep(NamedTuple):
    step_type: Any
    reward: Any
    observation: Any
    state: Any
    action: Any
    success: Any

    def first(self):
        return self.step_type == StepType.FIRST

    def mid(self):
        return self.step_type == StepType.MID

    def last(self):
        return self.step_type == StepType.LAST

    def __getitem__(self, attr):
        if isinstance(attr, str):
            return getattr(self, attr)
        else:
            return tuple.__getitem__(self, attr)
