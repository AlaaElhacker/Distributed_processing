"""Experiment service: the layer between the GUI and backend.experiment_runner.

No Qt here. The GUI only talks to this class:

    svc = ExperimentService()
    svc.start(cfg)              # returns immediately, work runs in a background thread
    svc.snapshot()              # call from a QTimer -> progress + CPU/RAM for Live Monitor
    svc.stop()                  # cooperative cancel (see note below)
    svc.history_table()         # DataFrame for the Results screen history table
    svc.get_result(job_id)      # {"runs", "summary", "config"} (or timeline dict)

Note on Stop: the runner checks for cancel *between* runs (tracker.check_cancel()),
so the run that is currently executing finishes first, then the experiment stops.
"""
from __future__ import annotations

import threading
import time

import pandas as pd

from backend.common import (
    ExperimentCancelled,
    ExperimentConfig,
    ProgressTracker,
    get_active_dask_info,
    size_label,
    terminate_one_dask_worker,
)
from backend.experiment_runner import run_experiment, run_timeline_comparison
from services.monitoring_service import MonitoringService

_FINAL_STATES = ("finished", "cancelled", "error")


class ExperimentService:
    def __init__(self, monitor: MonitoringService | None = None, exporter=None):
        self.tracker = ProgressTracker()
        self.monitor = monitor or MonitoringService()
        self.exporter = exporter
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._history: list[dict] = exporter.load_history() if exporter is not None else []
        self._next_id = max((int(r["id"]) for r in self._history), default=0) + 1

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def snapshot(self) -> dict:
        """Everything the Live Monitor screen shows, in one dict."""
        snap = self.tracker.snapshot()
        res = self.monitor.latest()
        snap.update(cpu_percent=res["cpu_percent"], ram_mb=res["ram_mb"],
                    child_processes=res["child_processes"], running=self.is_running)
        return snap

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the job ends (handy for tests). True if it ended."""
        if self._thread is not None:
            self._thread.join(timeout)
        return not self.is_running

    # ------------------------------------------------------------------
    # start / stop
    # ------------------------------------------------------------------
    def start(self, cfg: ExperimentConfig) -> int:
        """Main comparison (+ workers/chunks experiments chosen in cfg). Returns job id."""
        cfg.validate()                       # fail fast, in the caller's thread
        return self._launch("experiment", cfg, lambda: run_experiment(cfg, self.tracker))

    def start_timeline(self, cfg: ExperimentConfig, backend: str = "multicore") -> int:
        """Chart 4 data: static / static+LPT / dynamic on the same workload."""
        cfg.validate()
        return self._launch("timeline", cfg,
                            lambda: run_timeline_comparison(cfg, self.tracker, backend))

    def stop(self):
        if self.is_running:
            self.tracker.cancel()
            self.tracker.log("Stop requested - finishing the current run first")

    def kill_one_dask_worker(self) -> str:
        """Manually terminate one active Dask worker using Dask APIs."""
        return terminate_one_dask_worker(self.tracker)

    def _start_fault_watcher(self, threshold_pct: int):
        def watch():
            while self.is_running and not self.tracker.cancelled:
                snap = self.tracker.snapshot()
                if snap.get("fault_injected"):
                    return
                if snap.get("dask_killable"):
                    total = max(snap["total_runs"], 1)
                    run_end_pct = 100.0 * (snap["done_runs"] + 1) / total
                    if threshold_pct <= run_end_pct:
                        time.sleep(0.25)
                        if self.is_running and not self.tracker.cancelled and get_active_dask_info()["killable"]:
                            try:
                                self.tracker.log(
                                    f"Auto fault-injection triggered at ~{threshold_pct}% threshold"
                                )
                                terminate_one_dask_worker(self.tracker)
                            except Exception as exc:
                                self.tracker.log(f"Auto fault-injection skipped: {exc}")
                            return
                time.sleep(0.08)

        threading.Thread(target=watch, name="fault-watcher", daemon=True).start()

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _launch(self, kind: str, cfg: ExperimentConfig, job) -> int:
        with self._lock:
            if self.is_running:
                raise RuntimeError("An experiment is already running")
            job_id = self._next_id
            self._next_id += 1
            self.tracker.reset()
            record = dict(id=job_id, kind=kind, config=cfg.to_dict(), status="running",
                          started_at=time.time(), finished_at=None, result=None,
                          error="", resources={})
            self._history.append(record)
            self._thread = threading.Thread(target=self._worker, args=(record, job),
                                            name=f"experiment-{job_id}", daemon=True)
            self.monitor.start()
            self._thread.start()
            if cfg.inject_fault and kind == "experiment":
                self._start_fault_watcher(int(cfg.fault_threshold_pct))
        return job_id

    def _worker(self, record: dict, job):
        status, error, result = "finished", "", None
        try:
            result = job()
        except ExperimentCancelled:
            status = "cancelled"
        except Exception as exc:             # the runner already marks the tracker as error
            status, error = "error", f"{type(exc).__name__}: {exc}"
            if self.tracker.snapshot()["state"] not in _FINAL_STATES:
                self.tracker.finish("error", error)
        finally:
            resources = self.monitor.stop()
            with self._lock:
                record.update(status=status, error=error, result=result,
                              resources=resources, finished_at=time.time())
                snapshot_record = dict(record)
            if self.exporter is not None:
                try:
                    self.exporter.save_job(snapshot_record)
                except Exception as exc:
                    self.tracker.log(f"Warning: failed to save job {snapshot_record['id']}: {exc}")

    # ------------------------------------------------------------------
    # history
    # ------------------------------------------------------------------
    def history_table(self) -> pd.DataFrame:
        """One row per past job, newest first (for the Results screen)."""
        with self._lock:
            records = list(self._history)
        rows = []
        for r in reversed(records):
            c = r["config"]
            rows.append({
                "id": r["id"],
                "kind": r["kind"],
                "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["started_at"])),
                "problem": c["problem"],
                "size": size_label(c["size"]),
                "modes": ", ".join(c["modes"]),
                "workers": c["workers"],
                "chunk": c["chunk_size"],
                "strategy": c["strategy"] + (" + LPT" if c["balance"] else ""),
                "reps": c["repetitions"],
                "status": r["status"],
                "duration_s": round((r["finished_at"] or time.time()) - r["started_at"], 2),
                "peak_ram_mb": round(r["resources"].get("peak_ram_mb", 0.0), 1),
            })
        return pd.DataFrame(rows)

    def get_record(self, job_id: int) -> dict | None:
        with self._lock:
            return next((r for r in self._history if r["id"] == job_id), None)

    def get_result(self, job_id: int):
        rec = self.get_record(job_id)
        return None if rec is None else rec["result"]

    def latest_result(self, kind: str = "experiment"):
        """Result of the newest finished job of this kind (what the charts should show)."""
        with self._lock:
            for r in reversed(self._history):
                if r["kind"] == kind and r["result"] is not None:
                    return r["result"]
        return None