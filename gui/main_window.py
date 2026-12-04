"""Main application window coordinating Sidebar, Configure, Monitor, and Results screens."""
from __future__ import annotations

from pathlib import Path
import threading

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QHBoxLayout, QMainWindow, QMessageBox, QStackedWidget, QWidget

from backend.common import DASK_AVAILABLE, ExperimentConfig
from gui.components.chart_widget import SafeFigureCanvas
from gui.components.sidebar import Sidebar
from gui.pages.configure import ConfigurePage
from gui.pages.monitor import MonitorPage
from gui.pages.results import ResultsPage
from services.experiment_service import ExperimentService
from services.export_service import ExportService


class MainWindow(QMainWindow):
    """Top-level desktop window integrating GUI -> Services -> Backend."""

    PAGE_CONFIGURE = 0
    PAGE_MONITOR = 1
    PAGE_RESULTS = 2

    def __init__(self, results_dir: str | Path = "results", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Parallel Compute — Distributed Processing Performance Studio")
        self.resize(1340, 860)
        self.setMinimumSize(1060, 700)

        self.exporter = ExportService(results_dir)
        self.service = ExperimentService(exporter=self.exporter)
        self._pending_timeline: tuple[ExperimentConfig, str] | None = None
        self._active_job_id: int | None = None

        self._build_ui()
        self._connect_signals()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(250)  # 4 Hz live monitoring
        self._poll_timer.timeout.connect(self._on_poll_tick)

        # Populate persisted history from results/jobs/ on startup
        self.results_page.refresh(self.service, select_latest=True)

    def _build_ui(self) -> None:
        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.sidebar = Sidebar()
        self.stack = QStackedWidget()

        self.configure_page = ConfigurePage()
        self.monitor_page = MonitorPage()
        self.results_page = ResultsPage(self.exporter)

        self.stack.addWidget(self.configure_page)
        self.stack.addWidget(self.monitor_page)
        self.stack.addWidget(self.results_page)

        root.addWidget(self.sidebar)
        root.addWidget(self.stack, 1)
        self.setCentralWidget(central)

    def _connect_signals(self) -> None:
        self.sidebar.page_selected.connect(self.navigate_to)
        self.configure_page.start_requested.connect(self._on_start_experiment)
        self.configure_page.timeline_requested.connect(self._on_start_timeline)
        self.configure_page.stop_requested.connect(self._on_stop_requested)
        self.monitor_page.stop_requested.connect(self._on_stop_requested)
        self.monitor_page.kill_worker_requested.connect(self._on_kill_worker_requested)
        self.results_page.timeline_requested.connect(self._on_start_timeline)

    def navigate_to(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        self.sidebar.set_active_index(index)

    # ------------------------------------------------------------------
    # Execution lifecycle
    # ------------------------------------------------------------------
    def _preferred_timeline_backend(self, cfg: ExperimentConfig) -> str:
        if "Multi-core" in cfg.modes:
            return "multicore"
        if "Distributed" in cfg.modes and DASK_AVAILABLE:
            return "dask"
        return "multicore"

    def _on_start_experiment(self, cfg: ExperimentConfig, run_timeline_after: bool) -> None:
        try:
            job_id = self.service.start(cfg)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot Start Experiment", str(exc))
            return

        self._active_job_id = job_id
        self._pending_timeline = (
            (cfg, self._preferred_timeline_backend(cfg)) if run_timeline_after else None
        )
        self._enter_running_ui(cfg.problem, "experiment")

    def _on_start_timeline(self, cfg: ExperimentConfig, backend: str) -> None:
        try:
            job_id = self.service.start_timeline(cfg, backend=backend)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot Start Timeline Comparison", str(exc))
            return

        self._active_job_id = job_id
        self._pending_timeline = None
        self._enter_running_ui(cfg.problem, "timeline")

    def _enter_running_ui(self, problem: str, kind: str) -> None:
        self.configure_page.set_running(True)
        self.results_page.set_running(True)
        self.monitor_page.set_job_context(problem, kind)
        self.navigate_to(self.PAGE_MONITOR)
        self._on_poll_tick()
        self._poll_timer.start()

    def _on_stop_requested(self) -> None:
        self._pending_timeline = None
        self.service.stop()
        self._on_poll_tick()

    def _on_kill_worker_requested(self) -> None:
        def _kill():
            try:
                self.service.kill_one_dask_worker()
            except Exception as exc:
                self.service.tracker.log(f"Worker termination failed: {exc}")

        threading.Thread(target=_kill, name="dask-kill-worker", daemon=True).start()

    def _on_poll_tick(self) -> None:
        snap = self.service.snapshot()
        history = self.service.monitor.history()
        self.monitor_page.update_view(snap, history)
        self.sidebar.update_status(
            snap["state"],
            f"{snap['mode']} • {snap['percent']:.0f}% ({snap['done_runs']}/{snap['total_runs']})"
            if snap["total_runs"]
            else snap["state"].title(),
        )

        if not snap["running"] and self._poll_timer.isActive():
            self._poll_timer.stop()
            self._handle_job_finished(snap)

    def _handle_job_finished(self, snap: dict) -> None:
        state = snap.get("state", "finished")
        self.results_page.refresh(self.service, select_latest=True)

        # Chain Worker Timeline Comparison automatically if requested and experiment succeeded
        if state == "finished" and self._pending_timeline is not None:
            tl_cfg, tl_backend = self._pending_timeline
            self._pending_timeline = None
            try:
                self._active_job_id = self.service.start_timeline(tl_cfg, backend=tl_backend)
                self.monitor_page.set_job_context(tl_cfg.problem, "timeline")
                self._poll_timer.start()
                return
            except Exception as exc:
                QMessageBox.warning(self, "Timeline Comparison Failed", str(exc))

        self.configure_page.set_running(False)
        self.results_page.set_running(False)

        if state == "finished":
            self.navigate_to(self.PAGE_RESULTS)
        elif state == "error":
            QMessageBox.critical(
                self,
                "Experiment Error",
                snap.get("error") or "The experiment terminated with an unexpected error.",
            )

    def closeEvent(self, event) -> None:
        self._poll_timer.stop()
        for canvas in self.findChildren(SafeFigureCanvas):
            canvas._draw_pending = False
        if self.service.is_running:
            self._pending_timeline = None
            self.service.stop()
            self.service.wait(timeout=10.0)
        super().closeEvent(event)
