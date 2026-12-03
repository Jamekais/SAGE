# Portions of this file are shared with DrM.
# Copyright (c) 2024 DrM authors
# The upstream MIT license is in LICENSES/DrM-MIT.txt.

"""Track training and evaluation metrics in CSV files and the console."""

import csv
import datetime
from collections import defaultdict

import torch
from termcolor import colored

COMMON_TRAIN_FORMAT = [
    ("frame", "F", "int"),
    ("step", "S", "int"),
    ("episode", "E", "int"),
    ("episode_length", "L", "int"),
    ("episode_reward", "R", "float"),
    ("total_time", "T", "time"),
]

COMMON_EVAL_FORMAT = [
    ("frame", "F", "int"),
    ("step", "S", "int"),
    ("episode", "E", "int"),
    ("episode_length", "L", "int"),
    ("episode_reward", "R", "float"),
    ("success_rate", "SR", "float"),
    ("total_time", "T", "time"),
]


class AverageMeter(object):
    def __init__(self):
        self._sum = 0
        self._count = 0

    def update(self, value, n=1):
        self._sum += value
        self._count += n

    def value(self):
        return self._sum / max(1, self._count)


class MetersGroup(object):
    def __init__(self, csv_file_name, formats):
        self._csv_file_name = csv_file_name
        self._formats = formats
        self._meters = defaultdict(AverageMeter)
        self._csv_file = None
        self._csv_writer = None

    def log(self, key, value, n=1):
        self._meters[key].update(value, n)

    def _prime_meters(self):
        data = dict()
        for key, meter in self._meters.items():
            if key.startswith("train"):
                key = key[len("train") + 1 :]
            else:
                key = key[len("eval") + 1 :]
            key = key.replace("/", "_")
            data[key] = meter.value()
        return data

    def _remove_old_entries(self, data):
        rows = []
        with self._csv_file_name.open("r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if float(row["episode"]) >= data["episode"]:
                    break
                rows.append(row)
        with self._csv_file_name.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=sorted(data.keys()), restval=0.0)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    def _dump_to_csv(self, data):
        if self._csv_writer is None:
            should_write_header = True
            if self._csv_file_name.exists():
                self._remove_old_entries(data)
                should_write_header = False

            self._csv_file = self._csv_file_name.open("a")
            self._csv_writer = csv.DictWriter(
                self._csv_file, fieldnames=sorted(data.keys()), restval=0.0
            )
            if should_write_header:
                self._csv_writer.writeheader()

        self._csv_writer.writerow(data)
        self._csv_file.flush()

    def _format(self, key, value, value_type):
        if value_type == "int":
            value = int(value)
            return f"{key}: {value}"
        elif value_type == "float":
            return f"{key}: {value:.04f}"
        elif value_type == "time":
            value = str(datetime.timedelta(seconds=int(value)))
            return f"{key}: {value}"
        else:
            raise ValueError(f"Invalid metric format: {value_type}")

    def _dump_to_console(self, data, prefix):
        prefix = colored(prefix, "yellow" if prefix == "train" else "green")
        pieces = [f"| {prefix: <14}"]
        for key, display_key, value_type in self._formats:
            value = data.get(key, 0)
            pieces.append(self._format(display_key, value, value_type))
        print(" | ".join(pieces), flush=True)

    def dump(self, step, prefix):
        if len(self._meters) == 0:
            return
        data = self._prime_meters()
        data["frame"] = step
        self._dump_to_csv(data)
        self._dump_to_console(data, prefix)
        self._meters.clear()


class Logger(object):
    def __init__(self, log_dir):
        self._log_dir = log_dir
        self._train_meters = MetersGroup(
            log_dir / "train.csv", formats=COMMON_TRAIN_FORMAT
        )
        self._eval_meters = MetersGroup(
            log_dir / "eval.csv", formats=COMMON_EVAL_FORMAT
        )

    def log(self, key, value, step):
        assert key.startswith("train") or key.startswith("eval")
        if type(value) is torch.Tensor:
            value = value.item()
        meters = self._train_meters if key.startswith("train") else self._eval_meters
        meters.log(key, value)

    def log_metrics(self, metrics, step, phase):
        for key, value in metrics.items():
            self.log(f"{phase}/{key}", value, step)

    def dump(self, step, phase=None):
        if phase is None or phase == "eval":
            self._eval_meters.dump(step, "eval")
        if phase is None or phase == "train":
            self._train_meters.dump(step, "train")

    def log_and_dump_ctx(self, step, phase):
        return LogAndDumpCtx(self, step, phase)


class LogAndDumpCtx:
    def __init__(self, logger, step, phase):
        self._logger = logger
        self._step = step
        self._phase = phase

    def __enter__(self):
        return self

    def __call__(self, key, value):
        self._logger.log(f"{self._phase}/{key}", value, self._step)

    def __exit__(self, *args):
        self._logger.dump(self._step, self._phase)
