"""Shared types and helpers used by the backend, services and GUI.

No GUI code here. Everything is plain Python so it can be tested without Qt.
"""
from __future__ import annotations

import os
import sys
import time
import platform
import threading
from contextlib import contextmanager
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import psutil

try:
    import dask
    import distributed
    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False

PROBLEMS = ("kmeans", "graph", "monte_carlo")
PROBLEM_TITLES = {"kmeans": "K-Means Clustering",
                  "graph": "Graph Processing",
                  "monte_carlo": "Monte Carlo Simulation"}
MODES = ("Sequential", "Multi-core") + (("Distributed",) if DASK_AVAILABLE else ())
PARALLEL_MODES = tuple(m for m in MODES if m != "Sequential")
STRATEGIES = ("static", "dynamic")
GRAPH_ALGORITHMS = ("bfs", "shortest_path", "pagerank", "degree_centrality")
EXPERIMENT_KINDS = ("modes", "workers", "chunks")

# Dataset sizes / chunk sizes per problem (the values required by the project text).
PRESETS = {
    "kmeans": dict(sizes=[10_000, 100_000, 1_000_000], main_size=100_000,
                   chunks=[100, 1_000, 10_000, 50_000], default_chunk=10_000),
    "monte_carlo": dict(sizes=[100_000, 1_000_000, 10_000_000], main_size=1_000_000,
                        chunks=[1_000, 10_000, 100_000, 500_000], default_chunk=100_000),
    "graph": dict(sizes=[(10_000, 50_000), (100_000, 500_000), (1_000_000, 5_000_000)],
                  main_size=(100_000, 500_000),
                  chunks=[1_000, 5_000, 10_000, 50_000], default_chunk=10_000),
}


class ExperimentCancelled(Exception):
    """Raised inside the runner when the user presses Stop."""


@dataclass
class ExperimentConfig:
    """Everything Screen 1 (Configure & Run) collects from the user."""
    problem: str = "kmeans"
    size: object = 10_000               # int, or (nodes, edges) for graph
    modes: tuple = MODES                # which execution modes to run
    workers: int = 4
    chunk_size: int = 10_000
    strategy: str = "dynamic"           # scheduling type
    balance: bool = False               # LPT load balancing
    repetitions: int = 3
    seed: int = 42
    # problem specific
    k: int = 5
    graph_algorithm: str = "pagerank"
    data_path: str | None = None        # load a dataset instead of generating one
    max_iter: int = 100
    # extra experiments on top of the main comparison
    experiments: tuple = ("modes",)     # subset of EXPERIMENT_KINDS
    worker_list: tuple = (1, 2, 4)
    chunk_list: tuple = ()              # empty -> PRESETS[problem]["chunks"]
    # optional deterministic fault injection (disabled by default)
    inject_fault: bool = False
    fault_threshold_pct: int = 50

    def validate(self):
        if self.problem not in PROBLEMS:
            raise ValueError(f"Unknown problem: {self.problem}")
        if self.workers < 1 or self.chunk_size < 1 or self.repetitions < 1:
            raise ValueError("workers, chunk_size and repetitions must be >= 1")
        if self.strategy not in STRATEGIES:
            raise ValueError("strategy must be static or dynamic")
        if not self.modes:
            raise ValueError("Select at least one execution mode")
        if self.problem == "graph" and self.graph_algorithm not in GRAPH_ALGORITHMS:
            raise ValueError(f"graph_algorithm must be one of {GRAPH_ALGORITHMS}")
        if not 0 <= int(self.fault_threshold_pct) <= 100:
            raise ValueError("fault_threshold_pct must be between 0 and 100")
        return self

    def to_dict(self):
        return asdict(self)


def default_config(problem: str) -> ExperimentConfig:
    p = PRESETS[problem]
    return ExperimentConfig(problem=problem, size=p["sizes"][0], chunk_size=p["default_chunk"],
                            workers=min(os.cpu_count() or 1, 4))


def size_key(size) -> int:
    """Sortable number for a problem size."""
    return size if isinstance(size, int) else size[1]


def size_label(size) -> str:
    return f"{size:,}" if isinstance(size, int) else f"{size[0]:,}n/{size[1]:,}e"


# =====================================================================
# Active Dask client registry (for safe UI worker inspection & termination)
# =====================================================================
_DASK_LOCK = threading.Lock()
_ACTIVE_DASK = {
    "client": None,
    "workers": [],
    "allow_kill": False,
    "killing": False,
}


def register_active_dask_client(client, allow_kill: bool = True) -> None:
    workers = []
    if client is not None:
        try:
            workers = sorted(client.scheduler_info().get("workers", {}).keys())
        except Exception:
            workers = []
    with _DASK_LOCK:
        _ACTIVE_DASK["client"] = client
        _ACTIVE_DASK["workers"] = workers
        _ACTIVE_DASK["allow_kill"] = bool(allow_kill)
        _ACTIVE_DASK["killing"] = False


def unregister_active_dask_client(client=None) -> None:
    with _DASK_LOCK:
        if client is None or _ACTIVE_DASK["client"] is client:
            _ACTIVE_DASK["client"] = None
            _ACTIVE_DASK["workers"] = []
            _ACTIVE_DASK["allow_kill"] = False
            _ACTIVE_DASK["killing"] = False


@contextmanager
def active_dask_client(client, allow_kill: bool = True):
    register_active_dask_client(client, allow_kill=allow_kill)
    try:
        yield
    finally:
        unregister_active_dask_client(client)


def get_active_dask_info() -> dict:
    with _DASK_LOCK:
        workers = list(_ACTIVE_DASK["workers"])
        active = _ACTIVE_DASK["client"] is not None
        killable = (
            active
            and _ACTIVE_DASK["allow_kill"]
            and not _ACTIVE_DASK["killing"]
            and len(workers) >= 2
        )
        return {
            "active": active,
            "workers": workers,
            "worker_count": len(workers),
            "killable": killable,
            "killing": _ACTIVE_DASK["killing"],
        }


def terminate_one_dask_worker(tracker: "ProgressTracker | None" = None) -> str:
    """Terminate one active Dask worker via Dask API so Dask detects loss and recovers."""
    with _DASK_LOCK:
        client = _ACTIVE_DASK["client"]
        if client is None:
            raise RuntimeError("No active Dask cluster is running.")
        if not _ACTIVE_DASK["allow_kill"]:
            raise RuntimeError("Worker termination is disabled for strict static pinned mode.")
        if _ACTIVE_DASK["killing"]:
            raise RuntimeError("Worker termination is already in progress.")
        _ACTIVE_DASK["killing"] = True

    try:
        info = client.scheduler_info()
        workers = sorted(info.get("workers", {}).keys())
        if len(workers) < 2:
            raise RuntimeError("Need at least 2 active Dask workers to demonstrate recovery.")
        target = workers[-1]
        meta = info["workers"].get(target, {})
        target_name = meta.get("name", target)
        if tracker is not None:
            tracker.mark_fault_injected(target)
            tracker.log(
                f"FAULT INJECTED: Terminating Dask worker W{target_name} ({target}) via Dask API..."
            )
        # Trigger an abrupt worker failure inside the worker process via Dask Client.run.
        try:
            client.run(os._exit, 1, workers=[target])
        except Exception:
            # Expected CommClosedError when the worker exits immediately inside client.run
            pass

        # Wait briefly for Dask scheduler to observe the lost worker and update worker list
        remaining = workers
        deadline = time.time() + 4.0
        while time.time() < deadline:
            try:
                cur = sorted(client.scheduler_info().get("workers", {}).keys())
                if target not in cur:
                    remaining = cur
                    break
            except Exception:
                break
            time.sleep(0.05)

        with _DASK_LOCK:
            _ACTIVE_DASK["workers"] = remaining

        if tracker is not None:
            tracker.log(
                f"Dask detected worker loss ({target}); rescheduling unfinished tasks across {len(remaining)} surviving/restarted worker(s)."
            )
        return target
    finally:
        with _DASK_LOCK:
            _ACTIVE_DASK["killing"] = False


class ProgressTracker:
    """Thread-safe state shared by the runner (writer) and the GUI (reader).

    The runner calls begin/set_current/task_done/run_finished/finish.
    The GUI calls snapshot() on a QTimer and cancel() when Stop is pressed.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self.reset()

    def reset(self):
        with self._lock:
            self._cancel.clear()
            self.state = "idle"          # idle | running | stopping | finished | cancelled | error
            self.current_mode = "-"
            self.current_label = ""
            self.total_runs = 0
            self.done_runs = 0
            self.completed_tasks = 0
            self.failed_tasks = 0
            self.active_workers = 0
            self.started_at = None
            self.finished_at = None
            self.error = ""
            self.events = []             # human readable log (failures, recovery, ...)
            self.last_run_time = 0.0
            self.last_run_label = ""
            self.fault_injected = False
            self.fault_run_pending = False
            self.fault_worker = ""
            self.fault_verified = ""

    # --- runner side -------------------------------------------------
    def begin(self, total_runs):
        with self._lock:
            self.total_runs, self.done_runs = total_runs, 0
            self.state, self.started_at, self.finished_at = "running", time.time(), None

    def add_total(self, n):
        with self._lock:
            self.total_runs += n

    def set_current(self, mode, workers, label=""):
        with self._lock:
            self.current_mode, self.active_workers, self.current_label = mode, workers, label

    def task_done(self, completed=1, failed=0):
        with self._lock:
            self.completed_tasks += completed
            self.failed_tasks += failed

    def record_run_time(self, seconds: float, label: str = ""):
        with self._lock:
            self.last_run_time = float(seconds)
            self.last_run_label = label

    def mark_fault_injected(self, worker: str = ""):
        with self._lock:
            self.fault_injected = True
            self.fault_run_pending = True
            self.fault_worker = worker

    def consume_fault_pending(self) -> bool:
        with self._lock:
            pending = self.fault_run_pending
            self.fault_run_pending = False
            return pending

    def mark_fault_verified(self, ok: bool, detail: str = ""):
        with self._lock:
            self.fault_verified = ("verified" if ok else "mismatch") + (f": {detail}" if detail else "")

    def run_finished(self):
        with self._lock:
            self.done_runs += 1

    def log(self, message):
        with self._lock:
            self.events.append((time.time(), message))

    def finish(self, state="finished", error=""):
        with self._lock:
            self.state, self.error, self.finished_at = state, error, time.time()
            self.active_workers = 0

    def check_cancel(self):
        if self._cancel.is_set():
            raise ExperimentCancelled()

    # --- GUI side ----------------------------------------------------
    def cancel(self):
        self._cancel.set()
        with self._lock:
            if self.state == "running":
                self.state = "stopping"

    @property
    def cancelled(self):
        return self._cancel.is_set()

    def snapshot(self) -> dict:
        dask_info = get_active_dask_info()
        with self._lock:
            end = self.finished_at or time.time()
            elapsed = (end - self.started_at) if self.started_at else 0.0
            pct = 100.0 * self.done_runs / self.total_runs if self.total_runs else 0.0
            return dict(state=self.state, mode=self.current_mode, label=self.current_label,
                        total_runs=self.total_runs, done_runs=self.done_runs, percent=pct,
                        completed_tasks=self.completed_tasks, failed_tasks=self.failed_tasks,
                        active_workers=self.active_workers, elapsed=elapsed,
                        error=self.error, events=list(self.events),
                        last_run_time=self.last_run_time, last_run_label=self.last_run_label,
                        fault_injected=self.fault_injected, fault_worker=self.fault_worker,
                        fault_verified=self.fault_verified,
                        dask_active=dask_info["active"],
                        dask_workers=dask_info["workers"],
                        dask_worker_count=dask_info["worker_count"],
                        dask_killable=dask_info["killable"])


def machine_info() -> dict:
    info = {
        "CPU": platform.processor() or platform.machine(),
        "Logical cores": os.cpu_count(),
        "Physical cores": psutil.cpu_count(logical=False),
        "RAM (GB)": round(psutil.virtual_memory().total / 1024 ** 3, 1),
        "OS": platform.platform(),
        "Python": sys.version.split()[0],
        "NumPy": np.__version__,
        "pandas": pd.__version__,
    }
    if DASK_AVAILABLE:
        info["Dask"] = dask.__version__
        info["distributed"] = distributed.__version__
    else:
        info["Dask"] = "not installed"
    return info