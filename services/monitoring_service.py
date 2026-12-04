"""Live resource monitoring for the Live Monitor screen.

No Qt here. A background thread samples the machine every `interval` seconds:
  * system-wide CPU %
  * RAM of this process + all its children (multiprocessing pool / Dask workers
    are children of the app, so they are included)
  * number of child processes (rough "alive workers" signal)

The GUI reads it with latest() / history() on a QTimer; the runner/service
calls start() before an experiment and stop() after it.

    mon = MonitoringService()
    mon.start()
    ...
    summary = mon.stop()   # {"avg_cpu_percent", "peak_ram_mb", "samples", "duration_s"}
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, asdict

import psutil


@dataclass(frozen=True)
class ResourceSample:
    t: float                # seconds since start()
    cpu_percent: float      # whole machine
    ram_mb: float           # app process tree
    child_processes: int


class MonitoringService:
    def __init__(self, interval: float = 0.5, max_samples: int = 1200):
        if interval <= 0:
            raise ValueError("interval must be positive")
        self.interval = float(interval)
        self._samples: deque[ResourceSample] = deque(maxlen=max_samples)
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._root = psutil.Process()
        self._reset_stats()

    # ------------------------------------------------------------------
    def _reset_stats(self):
        self._t0 = None
        self._cpu_sum = 0.0
        self._count = 0
        self._peak_ram = 0.0
        self._duration = 0.0
        self._samples.clear()

    def _read_ram_and_children(self):
        try:
            children = self._root.children(recursive=True)
        except psutil.Error:
            children = []
        total = 0
        for proc in [self._root] + children:
            try:
                total += proc.memory_info().rss
            except psutil.Error:
                pass
        return total / 1024 ** 2, len(children)

    def _take_sample(self):
        ram, n_children = self._read_ram_and_children()
        cpu = psutil.cpu_percent(interval=None)
        sample = ResourceSample(time.perf_counter() - self._t0, cpu, ram, n_children)
        with self._lock:
            self._samples.append(sample)
            self._cpu_sum += cpu
            self._count += 1
            self._peak_ram = max(self._peak_ram, ram)

    def _loop(self):
        while not self._stop_evt.wait(self.interval):
            self._take_sample()

    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.running:
            return
        with self._lock:
            self._reset_stats()
            self._t0 = time.perf_counter()
        psutil.cpu_percent(interval=None)      # first call only primes the counter
        self._stop_evt.clear()
        self._take_sample()                    # so the GUI has data immediately
        self._thread = threading.Thread(target=self._loop, name="monitor", daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        if self._thread is not None:
            self._stop_evt.set()
            self._thread.join()
            self._thread = None
            self._take_sample()                # final point (catches the last RAM peak)
            with self._lock:
                self._duration = time.perf_counter() - self._t0
        return self.summary()

    # ------------------------------------------------------------------
    def latest(self) -> dict:
        """Newest sample as a dict (zeros before the first sample)."""
        with self._lock:
            if not self._samples:
                return asdict(ResourceSample(0.0, 0.0, 0.0, 0))
            return asdict(self._samples[-1])

    def history(self) -> list[dict]:
        """All kept samples, oldest first (for live line charts)."""
        with self._lock:
            return [asdict(s) for s in self._samples]

    def summary(self) -> dict:
        with self._lock:
            duration = self._duration or (time.perf_counter() - self._t0 if self._t0 else 0.0)
            return {"avg_cpu_percent": self._cpu_sum / self._count if self._count else 0.0,
                    "peak_ram_mb": self._peak_ram,
                    "samples": self._count,
                    "duration_s": duration}

    # context-manager sugar
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False