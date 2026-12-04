"""Screen 2: Live Monitor — real-time progress, worker status, resource charts, and cancellation."""
from __future__ import annotations

import os
import time

os.environ.setdefault("QT_API", "pyside6")

from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from backend.common import PROBLEM_TITLES
from gui.components.chart_widget import SafeFigureCanvas, page_header
from gui.components.metric_card import MetricCard
from gui.styles.theme import (
    ACCENT,
    BORDER_STRONG,
    DANGER,
    PRIMARY,
    SUCCESS,
    SURFACE,
    SURFACE_ALT,
    TEXT,
    TEXT_BRIGHT,
    TEXT_MUTED,
    WARNING,
    state_badge_style,
)


def _fmt_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(seconds, 60)
    return f"{int(mins):02d}:{secs:04.1f}"


class _LiveTelemetryChart(QFrame):
    """Persistent dual-panel matplotlib chart for live CPU % and RAM MB."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(260)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)

        hdr = QLabel("Live System Telemetry (CPU & Process-Tree RAM)")
        hdr.setObjectName("SectionTitle")
        lay.addWidget(hdr)

        self._fig = Figure(figsize=(8, 3.2), facecolor=SURFACE)
        self._ax_cpu, self._ax_ram = self._fig.subplots(1, 2)

        for ax, title, ylabel in (
            (self._ax_cpu, "CPU Utilization (%)", "CPU %"),
            (self._ax_ram, "Memory Consumption (MB)", "RAM (MB)"),
        ):
            ax.set_facecolor(SURFACE_ALT)
            ax.set_title(title, color=TEXT_BRIGHT, fontsize=10, fontweight="bold")
            ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
            ax.set_xlabel("Elapsed (s)", color=TEXT_MUTED, fontsize=9)
            ax.tick_params(colors=TEXT_MUTED, labelsize=8)
            for sp in ax.spines.values():
                sp.set_color(BORDER_STRONG)
            ax.grid(True, color="#263248", alpha=0.55)

        (self._cpu_line,) = self._ax_cpu.plot([], [], color=PRIMARY, linewidth=2.0)
        (self._ram_line,) = self._ax_ram.plot([], [], color=ACCENT, linewidth=2.0)
        self._ax_cpu.set_ylim(0, 105)
        self._fig.tight_layout()

        self._canvas = SafeFigureCanvas(self._fig)
        self._canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(self._canvas, 1)

    def update_samples(self, samples: list[dict]) -> None:
        if not samples:
            self._cpu_line.set_data([], [])
            self._ram_line.set_data([], [])
            self._canvas.draw_idle()
            return

        ts = [s["t"] for s in samples]
        cpus = [s["cpu_percent"] for s in samples]
        rams = [s["ram_mb"] for s in samples]

        self._cpu_line.set_data(ts, cpus)
        self._ram_line.set_data(ts, rams)

        xmax = max(ts[-1], 1.0)
        self._ax_cpu.set_xlim(0, xmax * 1.05)
        self._ax_cpu.set_ylim(0, max(105.0, max(cpus) * 1.1))

        self._ax_ram.set_xlim(0, xmax * 1.05)
        ram_min = max(0.0, min(rams) * 0.9)
        ram_max = max(rams) * 1.15 if max(rams) > 0 else 100.0
        if ram_max <= ram_min:
            ram_max = ram_min + 10.0
        self._ax_ram.set_ylim(ram_min, ram_max)

        self._canvas.draw_idle()


class MonitorPage(QWidget):
    """Live Monitor screen displaying active execution telemetry."""

    stop_requested = Signal()
    kill_worker_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Page")
        self._current_algorithm = "-"
        self._last_event_count = 0
        self._kill_pending = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        # Top header + Kill One Worker + Stop buttons
        top_row = QHBoxLayout()
        top_row.addWidget(
            page_header(
                "Live Execution Monitor",
                "Real-time progress, worker utilization, fault injection, and system resource consumption.",
            ),
            1,
        )
        self._btn_kill_worker = QPushButton("Kill One Worker")
        self._btn_kill_worker.setProperty("role", "warning")
        self._btn_kill_worker.setEnabled(False)
        self._btn_kill_worker.setToolTip(
            "Enabled during an active Distributed (Dask) run with 2+ workers to test fault tolerance."
        )
        self._btn_kill_worker.clicked.connect(self._on_kill_clicked)

        self._btn_stop = QPushButton("Stop Experiment")
        self._btn_stop.setProperty("role", "danger")
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self.stop_requested.emit)
        top_row.addWidget(self._btn_kill_worker, 0, Qt.AlignVCenter)
        top_row.addSpacing(8)
        top_row.addWidget(self._btn_stop, 0, Qt.AlignVCenter)
        root.addLayout(top_row)

        # Banner card: Algorithm, Mode, State Badge, Progress Bar
        prog_card = QFrame()
        prog_card.setObjectName("Card")
        pc_lay = QVBoxLayout(prog_card)
        pc_lay.setContentsMargins(18, 14, 18, 14)
        pc_lay.setSpacing(10)

        meta_row = QHBoxLayout()
        self._algo_label = QLabel("Algorithm: -")
        self._algo_label.setObjectName("SectionTitle")
        self._mode_label = QLabel("Mode: -")
        self._mode_label.setObjectName("SectionTitle")
        self._phase_label = QLabel("Phase: Waiting to start")
        self._phase_label.setObjectName("Muted")
        self._state_badge = QLabel("IDLE")
        self._state_badge.setStyleSheet(state_badge_style("idle"))

        meta_row.addWidget(self._algo_label)
        meta_row.addSpacing(20)
        meta_row.addWidget(self._mode_label)
        meta_row.addSpacing(20)
        meta_row.addWidget(self._phase_label, 1)
        meta_row.addWidget(self._state_badge)
        pc_lay.addLayout(meta_row)

        bar_row = QHBoxLayout()
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setFormat("%p%")
        self._runs_label = QLabel("0 / 0 runs")
        self._runs_label.setObjectName("Muted")
        bar_row.addWidget(self._progress_bar, 1)
        bar_row.addSpacing(12)
        bar_row.addWidget(self._runs_label)
        pc_lay.addLayout(bar_row)

        root.addWidget(prog_card)

        # Metric cards grid (2 rows x 4 cards or 1 row of 6/7)
        cards_grid = QGridLayout()
        cards_grid.setSpacing(12)

        self._card_elapsed = MetricCard("Elapsed Time", "0.0s", "Wall-clock duration")
        self._card_workers = MetricCard("Active Workers", "0", "0 child processes", accent=PRIMARY)
        self._card_completed = MetricCard("Completed Tasks", "0", "Total finished tasks", accent=SUCCESS)
        self._card_failed = MetricCard("Failed Tasks", "0", "Task failures", accent=DANGER)
        self._card_cpu = MetricCard("CPU Utilization", "0.0%", "Machine-wide CPU", accent=PRIMARY)
        self._card_ram = MetricCard("RAM Consumption", "0.0 MB", "App + worker tree", accent=ACCENT)
        self._card_last_run = MetricCard("Last Run Time", "-", "Most recent run duration", accent=ACCENT)
        self._card_worker_status = MetricCard("Worker Status", "Idle", "No active pool")

        cards = [
            self._card_elapsed,
            self._card_workers,
            self._card_completed,
            self._card_failed,
            self._card_cpu,
            self._card_ram,
            self._card_last_run,
            self._card_worker_status,
        ]
        for idx, card_w in enumerate(cards):
            cards_grid.addWidget(card_w, idx // 4, idx % 4)
        root.addLayout(cards_grid)

        # Live Telemetry Chart
        self._chart = _LiveTelemetryChart()
        root.addWidget(self._chart, 2)

        # Event Log
        log_card = QFrame()
        log_card.setObjectName("Card")
        log_lay = QVBoxLayout(log_card)
        log_lay.setContentsMargins(14, 12, 14, 12)
        log_lay.setSpacing(6)
        log_hdr = QLabel("Execution Event Log")
        log_hdr.setObjectName("SectionTitle")
        self._log_box = QPlainTextEdit()
        self._log_box.setReadOnly(True)
        self._log_box.setMaximumHeight(140)
        self._log_box.setPlaceholderText("Live events, warnings, and cancellation notices appear here...")
        log_lay.addWidget(log_hdr)
        log_lay.addWidget(self._log_box)
        root.addWidget(log_card, 1)

    def _on_kill_clicked(self) -> None:
        self._kill_pending = True
        self._btn_kill_worker.setEnabled(False)
        self.kill_worker_requested.emit()

    def set_job_context(self, problem: str, kind: str = "experiment") -> None:
        title = PROBLEM_TITLES.get(problem, problem)
        suffix = " (Timeline)" if kind == "timeline" else ""
        self._current_algorithm = f"{title}{suffix}"
        self._algo_label.setText(f"Algorithm: {self._current_algorithm}")
        self._last_event_count = 0
        self._kill_pending = False
        self._btn_kill_worker.setEnabled(False)
        self._card_last_run.set_value("-")
        self._card_last_run.set_subtitle("Most recent run duration")
        self._log_box.clear()

    def update_view(self, snap: dict, history: list[dict]) -> None:
        state = snap.get("state", "idle")
        running = bool(snap.get("running", False))
        mode = snap.get("mode", "-")
        label = snap.get("label", "")
        done_runs = int(snap.get("done_runs", 0))
        total_runs = int(snap.get("total_runs", 0))
        pct = float(snap.get("percent", 0.0))
        elapsed = float(snap.get("elapsed", 0.0))
        active_workers = int(snap.get("active_workers", 0))
        child_procs = int(snap.get("child_processes", 0))
        completed_tasks = int(snap.get("completed_tasks", 0))
        failed_tasks = int(snap.get("failed_tasks", 0))
        cpu_pct = float(snap.get("cpu_percent", 0.0))
        ram_mb = float(snap.get("ram_mb", 0.0))
        last_run_time = float(snap.get("last_run_time", 0.0))
        last_run_label = snap.get("last_run_label", "")
        dask_killable = bool(snap.get("dask_killable", False))
        fault_injected = bool(snap.get("fault_injected", False))
        fault_verified = snap.get("fault_verified", "")
        error = snap.get("error", "")
        events = snap.get("events", [])

        if not running:
            self._kill_pending = False

        self._btn_stop.setEnabled(running and state != "stopping")
        self._btn_kill_worker.setEnabled(
            running and dask_killable and (not fault_injected) and (not self._kill_pending)
        )
        self._mode_label.setText(f"Mode: {mode}")
        if error:
            self._phase_label.setText(f"Error: {error}")
            self._phase_label.setStyleSheet(f"color: {DANGER};")
        else:
            self._phase_label.setText(f"Current: {label or state.title()}")
            self._phase_label.setStyleSheet("")

        self._state_badge.setText(state.upper())
        self._state_badge.setStyleSheet(state_badge_style(state))

        self._progress_bar.setValue(int(round(min(max(pct, 0.0), 100.0))))
        self._runs_label.setText(f"{done_runs} / {total_runs} runs ({pct:.1f}%)")

        self._card_elapsed.set_value(_fmt_elapsed(elapsed))
        self._card_workers.set_value(str(active_workers))
        self._card_workers.set_subtitle(f"{child_procs} live child process(es)")
        self._card_completed.set_value(f"{completed_tasks:,}")
        self._card_failed.set_value(f"{failed_tasks:,}")
        self._card_failed.set_color(DANGER if failed_tasks > 0 else TEXT_MUTED)
        self._card_cpu.set_value(f"{cpu_pct:.1f}%")
        self._card_ram.set_value(f"{ram_mb:.1f} MB")
        if last_run_time > 0:
            self._card_last_run.set_value(f"{last_run_time:.3f}s")
            self._card_last_run.set_subtitle(last_run_label or "Completed run")

        # Worker status synthesis
        if state == "stopping":
            w_status, w_sub, w_col = "Stopping", "Finishing current run...", WARNING
        elif state == "running":
            if fault_injected and not fault_verified:
                w_status, w_sub, w_col = "Recovering", "Dask rescheduling tasks...", WARNING
            elif mode == "Sequential":
                w_status, w_sub, w_col = "Single-Thread", "Main compute worker", PRIMARY
            elif child_procs > 0:
                w_status, w_sub, w_col = "Active Pool", f"{child_procs} worker processes alive", SUCCESS
            else:
                w_status, w_sub, w_col = "Initializing", f"Target {active_workers} workers", ACCENT
        elif state == "finished":
            if fault_verified.startswith("verified"):
                w_status, w_sub, w_col = "Recovered OK", "Verified vs Sequential", SUCCESS
            else:
                w_status, w_sub, w_col = "Completed", "All workers shut down cleanly", SUCCESS
        elif state == "cancelled":
            w_status, w_sub, w_col = "Cancelled", "Workers stopped safely", WARNING
        elif state == "error":
            w_status, w_sub, w_col = "Failed", "See event log / error", DANGER
        else:
            w_status, w_sub, w_col = "Idle", "No active pool", TEXT_MUTED

        self._card_worker_status.set_value(w_status)
        self._card_worker_status.set_subtitle(w_sub)
        self._card_worker_status.set_color(w_col)

        # Live telemetry chart
        self._chart.update_samples(history)

        # Append any new events
        if len(events) > self._last_event_count:
            for ts, msg in events[self._last_event_count:]:
                stamp = time.strftime("%H:%M:%S", time.localtime(ts))
                self._log_box.appendPlainText(f"[{stamp}] {msg}")
            self._last_event_count = len(events)
