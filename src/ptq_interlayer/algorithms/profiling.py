"""Small opt-in profiler used by PTQ research experiments."""

import time

import torch


class PhaseProfiler:
    """Accumulate synchronized wall time for explicitly marked algorithm phases."""

    def __init__(self):
        self.enabled = False
        self.times = {}

    @staticmethod
    def synchronize():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def start(self):
        if not self.enabled:
            return None
        self.synchronize()
        return time.perf_counter()

    def stop(self, phase, start_time):
        if start_time is None:
            return
        self.synchronize()
        elapsed = time.perf_counter() - start_time
        self.times[phase] = self.times.get(phase, 0.0) + elapsed
