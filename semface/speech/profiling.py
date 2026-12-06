"""Per-stage timing and GPU-memory measurement.

GPU memory is sampled device-wide with `torch.cuda.mem_get_info` rather than
`torch.cuda.max_memory_allocated`, because the ASR model runs on CTranslate2,
whose allocations PyTorch does not track.
"""

import gc
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch


@dataclass
class StageStats:
    name: str
    seconds: float = 0.0
    peak_gpu_mb: float | None = None


@dataclass
class Profile:
    stages: list[StageStats] = field(default_factory=list)

    @contextmanager
    def stage(self, name: str):
        stats = StageStats(name)
        sampler = _GpuPeakSampler() if torch.cuda.is_available() else None
        if sampler:
            sampler.start()
        t0 = time.perf_counter()
        try:
            yield stats
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            stats.seconds = time.perf_counter() - t0
            if sampler:
                stats.peak_gpu_mb = sampler.stop()
            self.stages.append(stats)

    def table(self) -> str:
        lines = [f"{'stage':<12}{'time (s)':>10}{'peak GPU (MB)':>16}"]
        for s in self.stages:
            gpu = f"{s.peak_gpu_mb:.0f}" if s.peak_gpu_mb is not None else "-"
            lines.append(f"{s.name:<12}{s.seconds:>10.2f}{gpu:>16}")
        lines.append(f"{'total':<12}{sum(s.seconds for s in self.stages):>10.2f}")
        return "\n".join(lines)


class _GpuPeakSampler:
    """Polls device-wide used memory in a background thread and keeps the maximum."""

    def __init__(self, interval: float = 0.05):
        self._interval = interval
        self._peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            free, total = torch.cuda.mem_get_info()
            self._peak = max(self._peak, total - free)
            self._stop.wait(self._interval)

    def start(self):
        self._thread.start()

    def stop(self) -> float:
        self._stop.set()
        self._thread.join()
        free, total = torch.cuda.mem_get_info()
        self._peak = max(self._peak, total - free)
        return self._peak / 1024**2


def release_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
