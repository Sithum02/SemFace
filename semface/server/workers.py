"""Dedicated worker threads: each owns its models (loaded inside the thread) and runs jobs in order.

GPU work never runs on the asyncio event loop. A worker's `init` builds its models in the worker
thread itself, with that thread's current CUDA device set first, so CUDA graphs, streams and the
default device all belong to the thread that uses them. Jobs are `fn(state, *args)`; `submit`
returns a concurrent.futures.Future (wrap it with asyncio.wrap_future on the loop).
"""
from __future__ import annotations

import concurrent.futures
import logging
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

log = logging.getLogger("semface.server.workers")

_STOP = object()


def set_thread_device(device: str | None) -> None:
    """Make `device` ("cuda:N") the current CUDA device of the calling thread."""
    if not device or not device.startswith("cuda"):
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_device(torch.device(device if ":" in device else "cuda:0"))
    except Exception as exc:  # no torch / no GPU: CPU stubs still work
        log.warning("could not select %s: %s", device, exc)


class Worker:
    def __init__(self, name: str, init: Callable[[], Any] | None = None, device: str | None = None,
                 start: bool = True):
        self.name = name
        self.device = device
        self.state: Any = None
        self.error: BaseException | None = None
        self.ready = threading.Event()
        self.busy_s = 0.0  # seconds spent in jobs
        self.jobs_done = 0
        self._init = init
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name=f"worker-{name}", daemon=True)
        if start:
            self._thread.start()

    def start(self) -> None:
        """Start a worker made with start=False (first imports of transformers etc. are not
        thread-safe, so model workers are started one after another)."""
        if not self._thread.is_alive() and not self.ready.is_set():
            self._thread.start()

    @property
    def backlog(self) -> int:
        return self._queue.qsize()

    def wait_ready(self, timeout: float | None = None) -> None:
        if not self.ready.wait(timeout):
            raise TimeoutError(f"worker {self.name} did not start in time")
        if self.error is not None:
            raise RuntimeError(f"worker {self.name} failed to start: {self.error}") from self.error

    def submit(self, fn: Callable[..., Any], *args: Any) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        self._queue.put((fn, args, future))
        return future

    def stop(self, timeout: float = 5.0) -> None:
        self._queue.put(_STOP)
        self._thread.join(timeout)

    def _run(self) -> None:
        set_thread_device(self.device)
        try:
            self.state = self._init() if self._init else None
        except BaseException as exc:  # reported by wait_ready
            log.exception("worker %s failed to start", self.name)
            self.error = exc
            self.ready.set()
            return
        self.ready.set()
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            fn, args, future = item
            if not future.set_running_or_notify_cancel():
                continue
            t0 = time.perf_counter()
            try:
                future.set_result(fn(self.state, *args))
            except BaseException as exc:
                log.exception("job on worker %s failed", self.name)
                future.set_exception(exc)
            finally:
                self.busy_s += time.perf_counter() - t0
                self.jobs_done += 1
