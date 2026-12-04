"""Screen 3: Results & Performance Analysis — summary cards, 4 charts, history, CSV & PDF export."""
from __future__ import annotations

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from backend.common import DASK_AVAILABLE, ExperimentConfig, PROBLEM_TITLES, size_label
from backend.scheduler import compare_scheduling
from gui.components.chart_widget import ChartView, DataFrameTable, page_header
from gui.components.metric_card import MetricCard
from gui.styles.theme import ACCENT, DANGER, PRIMARY, SUCCESS, TEXT_MUTED, WARNING
from services.chart_services import build_all, fig_chunk, fig_speedup, fig_time, fig_timeline
from services.export_service import ExportService


class ResultsPage(QWidget):
    """Results & Performance Analysis dashboard."""

    timeline_requested = Signal(object, str)    # (ExperimentConfig, backend)

    def __init__(self, exporter: ExportService, parent=None):
        super().__init__(parent)
        self.setObjectName("Page")
        self._exporter = exporter
        self._exp_result: dict | None = None
        self._timeline_result: dict | None = None
        self._history_df = pd.DataFrame()
        self._record_lookup = None
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)

        container = QWidget()
        container.setObjectName("Page")
        scroll.setWidget(container)

        root = QVBoxLayout(container)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        # Header + Export toolbar
        top_row = QHBoxLayout()
        top_row.addWidget(
            page_header(
                "Results & Performance Analysis",
                "Compare execution modes, scaling efficiency, chunk effects, worker timelines, and export reports.",
            ),
            1,
        )

        export_box = QHBoxLayout()
        export_box.setSpacing(8)
        self._btn_csv_summary = QPushButton("Summary CSV")
        self._btn_csv_runs = QPushButton("Runs CSV")
        self._btn_csv_timeline = QPushButton("Timeline CSV")
        self._btn_csv_history = QPushButton("History CSV")
        self._btn_pdf = QPushButton("Export PDF Report")
        self._btn_pdf.setProperty("role", "primary")

        self._btn_csv_summary.clicked.connect(self._export_summary_csv)
        self._btn_csv_runs.clicked.connect(self._export_runs_csv)
        self._btn_csv_timeline.clicked.connect(self._export_timeline_csv)
        self._btn_csv_history.clicked.connect(self._export_history_csv)
        self._btn_pdf.clicked.connect(self._export_pdf)

        for b in (
            self._btn_csv_summary,
            self._btn_csv_runs,
            self._btn_csv_timeline,
            self._btn_csv_history,
            self._btn_pdf,
        ):
            export_box.addWidget(b)
        top_row.addLayout(export_box)
        root.addLayout(top_row)

        # Active experiment context bar
        self._ctx_label = QLabel("No experiment selected. Run an experiment or select one from History below.")
        self._ctx_label.setObjectName("Muted")
        root.addWidget(self._ctx_label)

        # Summary Cards (6 required KPIs)
        cards_grid = QGridLayout()
        cards_grid.setSpacing(12)

        self._card_time = MetricCard("Execution Time", "-", "Best mean parallel / seq", accent=PRIMARY)
        self._card_speedup = MetricCard("Peak Speedup", "-", "Sequential / Parallel", accent=ACCENT)
        self._card_efficiency = MetricCard("Parallel Efficiency", "-", "Speedup / Workers", accent=SUCCESS)
        self._card_overhead = MetricCard("Est. Overhead", "-", "Estimated parallel/comm overhead", accent=WARNING)
        self._card_memory = MetricCard("Peak Memory", "-", "Max RSS across runs", accent=ACCENT)
        self._card_cpu = MetricCard("Avg CPU Usage", "-", "Mean machine CPU %", accent=PRIMARY)
        self._card_startup = MetricCard("Avg Startup", "-", "Pool / cluster init time", accent=TEXT_MUTED)
        self._card_tasks = MetricCard("Tasks (OK / Failed)", "-", "Completed / Failed tasks", accent=SUCCESS)

        for idx, cw in enumerate(
            (
                self._card_time,
                self._card_speedup,
                self._card_efficiency,
                self._card_overhead,
                self._card_memory,
                self._card_cpu,
                self._card_startup,
                self._card_tasks,
            )
        ):
            cards_grid.addWidget(cw, idx // 4, idx % 4)
        root.addLayout(cards_grid)

        # Main Chart Tabs (4 Required Charts + Data Tables)
        self._tabs = QTabWidget()
        self._tabs.setMinimumHeight(460)

        self._chart_time = ChartView()
        self._chart_speedup = ChartView()
        self._chart_chunk = ChartView()

        # Chart 4 tab includes a quick-run timeline bar
        tl_tab = QWidget()
        tl_lay = QVBoxLayout(tl_tab)
        tl_lay.setContentsMargins(10, 10, 10, 10)
        tl_lay.setSpacing(8)
        tl_bar = QHBoxLayout()
        tl_info = QLabel("Compare Static (unbalanced), Static + LPT (balanced), and Dynamic scheduling on skewed tasks:")
        tl_info.setObjectName("Muted")
        self._tl_backend_combo = QComboBox()
        self._tl_backend_combo.addItem("Multi-core", "multicore")
        if DASK_AVAILABLE:
            self._tl_backend_combo.addItem("Distributed (Dask)", "dask")
        self._btn_run_tl = QPushButton("Run Timeline Comparison")
        self._btn_run_tl.setProperty("role", "accent")
        self._btn_run_tl.clicked.connect(self._on_run_timeline_clicked)
        tl_bar.addWidget(tl_info, 1)
        tl_bar.addWidget(self._tl_backend_combo)
        tl_bar.addWidget(self._btn_run_tl)
        tl_lay.addLayout(tl_bar)
        self._chart_timeline = ChartView()
        tl_lay.addWidget(self._chart_timeline, 1)

        # Detailed Data Tables Tab
        tables_tab = QWidget()
        tbl_lay = QVBoxLayout(tables_tab)
        tbl_lay.setContentsMargins(10, 10, 10, 10)
        sub_tabs = QTabWidget()
        self._summary_table = DataFrameTable()
        self._runs_table = DataFrameTable()
        self._timeline_table = DataFrameTable()
        sub_tabs.addTab(self._summary_table, "Summary Metrics")
        sub_tabs.addTab(self._runs_table, "All Runs")
        sub_tabs.addTab(self._timeline_table, "Scheduling Comparison")
        tbl_lay.addWidget(sub_tabs)

        self._tabs.addTab(self._wrap_chart(self._chart_time), "1. Execution Time")
        self._tabs.addTab(self._wrap_chart(self._chart_speedup), "2. Speedup & Efficiency")
        self._tabs.addTab(self._wrap_chart(self._chart_chunk), "3. Chunk Size Analysis")
        self._tabs.addTab(tl_tab, "4. Worker Timeline")
        self._tabs.addTab(tables_tab, "Detailed Tables")
        root.addWidget(self._tabs)

        # History Table Card
        hist_card = QFrame()
        hist_card.setObjectName("Card")
        h_lay = QVBoxLayout(hist_card)
        h_lay.setContentsMargins(16, 12, 16, 14)
        h_lay.setSpacing(8)
        h_hdr_row = QHBoxLayout()
        h_title = QLabel("Experiment History (select a row to inspect results)")
        h_title.setObjectName("SectionTitle")
        h_hdr_row.addWidget(h_title, 1)
        h_lay.addLayout(h_hdr_row)

        self._history_table = DataFrameTable()
        self._history_table.setMinimumHeight(200)
        self._history_table.selectionModel().selectionChanged.connect(self._on_history_selected)
        h_lay.addWidget(self._history_table)
        root.addWidget(hist_card)

        self._render_charts()
        self._update_buttons()

    @staticmethod
    def _wrap_chart(view: ChartView) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.addWidget(view)
        return w

    # ------------------------------------------------------------------
    # Data updates
    # ------------------------------------------------------------------
    def refresh(self, service, select_latest: bool = False) -> None:
        """Refresh history table and optionally load latest experiment + timeline results."""
        self._record_lookup = service.get_record
        self._history_df = service.history_table()
        self._history_table.set_frame(self._history_df)

        if select_latest or self._exp_result is None:
            latest_exp = service.latest_result("experiment")
            if latest_exp is not None:
                self._exp_result = latest_exp
        if select_latest or self._timeline_result is None:
            latest_tl = service.latest_result("timeline")
            if latest_tl is not None:
                self._timeline_result = latest_tl

        self._update_summary_cards()
        self._render_charts()
        self._update_tables()
        self._update_buttons()

    def set_running(self, running: bool) -> None:
        self._btn_run_tl.setEnabled(not running and self._exp_result is not None)

    def _on_history_selected(self) -> None:
        row = self._history_table.selected_row()
        if row < 0 or row >= len(self._history_df) or self._record_lookup is None:
            return
        job_id = int(self._history_df.iloc[row]["id"])
        rec = self._record_lookup(job_id)
        if rec is None or rec.get("result") is None:
            return
        if rec["kind"] == "experiment":
            self._exp_result = rec["result"]
        elif rec["kind"] == "timeline":
            self._timeline_result = rec["result"]
            self._tabs.setCurrentIndex(3)
        self._update_summary_cards(rec)
        self._render_charts()
        self._update_tables()
        self._update_buttons()

    def _update_summary_cards(self, record: dict | None = None) -> None:
        prefer_timeline = record is not None and record.get("kind") == "timeline"
        if self._exp_result is not None and not prefer_timeline:
            cfg = self._exp_result.get("config", {})
            summ = self._exp_result["summary"]
            runs = self._exp_result["runs"]

            prob = PROBLEM_TITLES.get(cfg.get("problem", ""), cfg.get("problem", "-"))
            sz = size_label(cfg["size"]) if "size" in cfg else "-"
            self._ctx_label.setText(
                f"Showing: {prob}  |  Size: {sz}  |  Workers: {cfg.get('workers', '-')}  |  "
                f"Chunk: {cfg.get('chunk_size', '-')}  |  Strategy: {cfg.get('strategy', '-')}"
            )

            best_time = float(summ["time_mean"].min()) if len(summ) else 0.0
            seq = summ[summ["mode"] == "Sequential"]["time_mean"]
            seq_str = f"Seq baseline: {seq.mean():.3f}s" if len(seq) else "Best mean run time"
            self._card_time.set_value(f"{best_time:.3f}s")
            self._card_time.set_subtitle(seq_str)

            par = summ[summ["mode"] != "Sequential"]
            if len(par) and par["speedup"].notna().any():
                max_spd = float(par["speedup"].max())
                best_row = par.loc[par["speedup"].idxmax()]
                eff_at_best = float(best_row["efficiency"]) * 100.0
                self._card_speedup.set_value(f"{max_spd:.2f}x")
                self._card_speedup.set_subtitle(f"{best_row['mode']} ({int(best_row['workers'])}w)")
                self._card_efficiency.set_value(f"{eff_at_best:.1f}%")
                self._card_efficiency.set_subtitle(f"Mean par eff: {par['efficiency'].mean() * 100:.1f}%")
            else:
                self._card_speedup.set_value("-")
                self._card_speedup.set_subtitle("Need parallel + seq run")
                self._card_efficiency.set_value("-")
                self._card_efficiency.set_subtitle("Need parallel + seq run")

            if len(par) and "overhead_s" in par and par["overhead_s"].notna().any():
                mean_ovh = float(par["overhead_s"].mean())
                mean_ovh_pct = float(par["overhead_pct"].mean()) if "overhead_pct" in par else 0.0
                mean_startup = float(par["startup_s"].mean()) if "startup_s" in par else 0.0
                self._card_overhead.set_value(f"{mean_ovh:.3f}s")
                self._card_overhead.set_subtitle(f"~{mean_ovh_pct:.1f}% est. of parallel run")
                self._card_startup.set_value(f"{mean_startup:.3f}s")
                self._card_startup.set_subtitle("Mean parallel init time")
            else:
                self._card_overhead.set_value("0.000s")
                self._card_overhead.set_subtitle("Sequential baseline only")
                self._card_startup.set_value("0.000s")
                self._card_startup.set_subtitle("No pool / cluster startup")

            peak_mem = float(runs["mem_mb"].max()) if "mem_mb" in runs and runs["mem_mb"].notna().any() else 0.0
            avg_cpu = float(runs["cpu_pct"].mean()) if "cpu_pct" in runs and runs["cpu_pct"].notna().any() else 0.0
            self._card_memory.set_value(f"{peak_mem:.1f} MB")
            self._card_cpu.set_value(f"{avg_cpu:.1f}%")

            completed = int(runs["tasks"].fillna(0).sum()) if "tasks" in runs else 0
            failed = int(runs["failed"].fillna(0).sum()) if "failed" in runs else 0
            self._card_tasks.set_value(f"{completed:,} / {failed:,}")
            self._card_tasks.set_color(WARNING if failed > 0 else SUCCESS)
            return

        if self._timeline_result is not None:
            comp = compare_scheduling(self._timeline_result)
            best_mk = float(comp["makespan_s"].min())
            tot_tasks = int(comp["tasks"].sum())
            tot_ok = int(comp["completed"].sum())
            tot_fail = int(comp["permanently_failed"].sum())
            avg_util = float(comp["avg_utilization"].mean()) * 100.0
            self._ctx_label.setText("Showing Worker Timeline Comparison results.")
            self._card_time.set_value(f"{best_mk:.3f}s")
            self._card_time.set_subtitle("Best makespan across scenarios")
            self._card_speedup.set_value("-")
            self._card_efficiency.set_value(f"{avg_util:.1f}%")
            self._card_efficiency.set_subtitle("Mean worker utilization")
            self._card_overhead.set_value("-")
            self._card_overhead.set_subtitle("See Scheduling Comparison table")
            self._card_startup.set_value(f"{float(comp.get('makespan_s', pd.Series([0])).max()):.3f}s")
            self._card_startup.set_subtitle("Slowest scenario makespan")
            self._card_memory.set_value("-")
            self._card_cpu.set_value("-")
            self._card_tasks.set_value(f"{tot_ok:,} / {tot_fail:,}")
            self._card_tasks.set_subtitle(f"Across {tot_tasks} scheduled tasks")
            self._card_tasks.set_color(DANGER if tot_fail > 0 else SUCCESS)

    def _render_charts(self) -> None:
        summary = self._exp_result["summary"] if self._exp_result is not None else None
        self._chart_time.set_figure(fig_time(summary))
        self._chart_speedup.set_figure(fig_speedup(summary))
        self._chart_chunk.set_figure(fig_chunk(summary))
        self._chart_timeline.set_figure(fig_timeline(self._timeline_result))

    def _update_tables(self) -> None:
        if self._exp_result is not None:
            self._summary_table.set_frame(self._exp_result["summary"])
            self._runs_table.set_frame(self._exp_result["runs"])
        else:
            self._summary_table.set_frame(pd.DataFrame())
            self._runs_table.set_frame(pd.DataFrame())

        if self._timeline_result is not None:
            self._timeline_table.set_frame(compare_scheduling(self._timeline_result))
        else:
            self._timeline_table.set_frame(pd.DataFrame())

    def _update_buttons(self) -> None:
        has_exp = self._exp_result is not None
        has_tl = bool(self._timeline_result)
        has_hist = not self._history_df.empty
        self._btn_csv_summary.setEnabled(has_exp)
        self._btn_csv_runs.setEnabled(has_exp)
        self._btn_pdf.setEnabled(has_exp)
        self._btn_csv_timeline.setEnabled(has_tl)
        self._btn_csv_history.setEnabled(has_hist)
        self._btn_run_tl.setEnabled(has_exp)

    def _on_run_timeline_clicked(self) -> None:
        if self._exp_result is None:
            return
        cfg_dict = dict(self._exp_result["config"])
        if isinstance(cfg_dict.get("size"), list):
            cfg_dict["size"] = tuple(cfg_dict["size"])
        for key in ("modes", "experiments", "worker_list", "chunk_list"):
            if key in cfg_dict and isinstance(cfg_dict[key], list):
                cfg_dict[key] = tuple(cfg_dict[key])
        cfg = ExperimentConfig(**cfg_dict)
        backend = str(self._tl_backend_combo.currentData())
        self.timeline_requested.emit(cfg, backend)

    # ------------------------------------------------------------------
    # Exports
    # ------------------------------------------------------------------
    def _export_summary_csv(self) -> None:
        if self._exp_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Summary CSV", "results/summary.csv", "CSV (*.csv)")
        if path:
            try:
                out = self._exporter.export_summary_csv(self._exp_result, path)
                QMessageBox.information(self, "Export Complete", f"Saved summary CSV to:\n{out}")
            except Exception as exc:
                QMessageBox.critical(self, "Export Failed", str(exc))

    def _export_runs_csv(self) -> None:
        if self._exp_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Runs CSV", "results/runs.csv", "CSV (*.csv)")
        if path:
            try:
                out = self._exporter.export_runs_csv(self._exp_result, path)
                QMessageBox.information(self, "Export Complete", f"Saved runs CSV to:\n{out}")
            except Exception as exc:
                QMessageBox.critical(self, "Export Failed", str(exc))

    def _export_history_csv(self) -> None:
        if self._history_df.empty:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export History CSV", "results/history.csv", "CSV (*.csv)")
        if path:
            try:
                out = self._exporter.export_history_csv(self._history_df, path)
                QMessageBox.information(self, "Export Complete", f"Saved history CSV to:\n{out}")
            except Exception as exc:
                QMessageBox.critical(self, "Export Failed", str(exc))

    def _export_timeline_csv(self) -> None:
        if not self._timeline_result:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Timeline CSV Prefix", "results/scheduling", "CSV Prefix (*)"
        )
        if path:
            try:
                prefix = path[:-4] if path.lower().endswith(".csv") else path
                outs = self._exporter.export_timeline_csv(self._timeline_result, prefix)
                QMessageBox.information(
                    self, "Export Complete", "Saved timeline CSVs:\n" + "\n".join(str(p) for p in outs)
                )
            except Exception as exc:
                QMessageBox.critical(self, "Export Failed", str(exc))

    def _export_pdf(self) -> None:
        if self._exp_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export PDF Performance Report", "results/report.pdf", "PDF (*.pdf)")
        if path:
            try:
                figs = build_all(self._exp_result["summary"], self._timeline_result)
                out = self._exporter.export_pdf_report(path, self._exp_result, figs)
                QMessageBox.information(self, "Export Complete", f"Saved PDF report to:\n{out}")
            except Exception as exc:
                QMessageBox.critical(self, "Export Failed", str(exc))
