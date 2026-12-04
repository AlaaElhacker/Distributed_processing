"""GUI & end-to-end integration tests for the Distributed Processing desktop application."""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import psutil
import pytest
from PySide6.QtWidgets import QApplication

from backend.common import DASK_AVAILABLE, ExperimentConfig
from gui.main_window import MainWindow
from gui.styles.theme import apply_theme
from services.chart_services import build_all


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    return app


def _pump_until(app, predicate, timeout: float = 45.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.05)
    app.processEvents()
    return predicate()


def _live_worker_children() -> list[psutil.Process]:
    me = psutil.Process()
    out = []
    for p in me.children(recursive=True):
        try:
            if not p.is_running():
                continue
            cmd = " ".join(p.cmdline())
            # Python macOS spawn keeps one global multiprocessing.resource_tracker process alive
            if "multiprocessing.resource_tracker" in cmd:
                continue
            out.append(p)
        except psutil.Error:
            pass
    return out


def _wait_children_gone(timeout: float = 5.0) -> int:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _live_worker_children():
            return 0
        time.sleep(0.1)
    return len(_live_worker_children())


def test_gui_navigation_and_dynamic_parameters(qapp, tmp_path):
    win = MainWindow(results_dir=tmp_path / "results")
    try:
        assert win.stack.count() == 3
        assert win.stack.currentIndex() == MainWindow.PAGE_CONFIGURE

        cfg_page = win.configure_page

        # Default: K-Means -> page 0 of param_stack, file loading enabled
        assert cfg_page._param_stack.currentIndex() == 0
        assert cfg_page._rb_file.isEnabled()

        # Switch to Graph -> page 1, PageRank selected -> max_iter visible
        idx_gr = cfg_page._algo_combo.findData("graph")
        cfg_page._algo_combo.setCurrentIndex(idx_gr)
        assert cfg_page._param_stack.currentIndex() == 1
        assert cfg_page._rb_file.isEnabled()
        assert not cfg_page._gr_iter_spin.isHidden()

        # Switch graph algorithm to BFS -> max_iter hidden
        idx_bfs = cfg_page._gr_algo_combo.findData("bfs")
        cfg_page._gr_algo_combo.setCurrentIndex(idx_bfs)
        assert cfg_page._gr_iter_spin.isHidden()

        # Switch to Monte Carlo -> page 2, file loading disabled
        idx_mc = cfg_page._algo_combo.findData("monte_carlo")
        cfg_page._algo_combo.setCurrentIndex(idx_mc)
        assert cfg_page._param_stack.currentIndex() == 2
        assert not cfg_page._rb_file.isEnabled()

        # Sidebar navigation works across all 3 screens
        win.navigate_to(MainWindow.PAGE_MONITOR)
        assert win.stack.currentIndex() == MainWindow.PAGE_MONITOR
        win.navigate_to(MainWindow.PAGE_RESULTS)
        assert win.stack.currentIndex() == MainWindow.PAGE_RESULTS
        win.navigate_to(MainWindow.PAGE_CONFIGURE)
        assert win.stack.currentIndex() == MainWindow.PAGE_CONFIGURE
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()
        gc.collect()


def test_gui_input_validation(qapp, tmp_path):
    win = MainWindow(results_dir=tmp_path / "results")
    try:
        cfg_page = win.configure_page

        # 1. No modes selected -> error
        cfg_page._chk_seq.setChecked(False)
        cfg_page._chk_multi.setChecked(False)
        cfg_page._chk_dask.setChecked(False)
        with pytest.raises(ValueError, match="execution mode"):
            cfg_page.build_config()

        cfg_page._chk_seq.setChecked(True)

        # 2. k > n_points in custom synthetic mode -> error
        cfg_page._rb_custom.setChecked(True)
        cfg_page._custom_n_spin.setValue(10)
        cfg_page._km_k_spin.setValue(25)
        with pytest.raises(ValueError, match="cannot exceed"):
            cfg_page.build_config()

        # 3. Missing file -> error
        cfg_page._km_k_spin.setValue(3)
        cfg_page._rb_file.setChecked(True)
        cfg_page._file_edit.setText(str(tmp_path / "nonexistent.csv"))
        with pytest.raises(ValueError, match="existing dataset file"):
            cfg_page.build_config()

        # 4. Valid CSV dataset file -> succeeds and captures size
        csv_path = tmp_path / "points.csv"
        np.savetxt(csv_path, np.random.default_rng(0).normal(size=(60, 2)), delimiter=",")
        cfg_page._file_edit.setText(str(csv_path))
        assert cfg_page._inspect_dataset_file(str(csv_path)) is True
        cfg = cfg_page.build_config()
        assert cfg.size == 60
        assert cfg.data_path == str(csv_path)
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()
        gc.collect()


def test_gui_end_to_end_kmeans_and_exports(qapp, tmp_path):
    results_dir = tmp_path / "results"
    win = MainWindow(results_dir=results_dir)
    try:
        cfg = ExperimentConfig(
            problem="kmeans",
            size=400,
            modes=("Sequential", "Multi-core"),
            workers=2,
            chunk_size=100,
            strategy="dynamic",
            repetitions=1,
            seed=42,
            k=3,
            max_iter=20,
            experiments=("modes", "workers", "chunks"),
            worker_list=(1, 2),
            chunk_list=(100, 200),
        )

        # Start experiment + chained timeline comparison through MainWindow
        win._on_start_experiment(cfg, run_timeline_after=True)
        assert win.stack.currentIndex() == MainWindow.PAGE_MONITOR
        assert win.configure_page._btn_start.isEnabled() is False
        assert win.monitor_page._btn_stop.isEnabled() is True

        # Wait for BOTH experiment and chained timeline to complete
        done = _pump_until(
            qapp,
            lambda: (not win.service.is_running) and (win._pending_timeline is None) and (not win._poll_timer.isActive()),
            timeout=60.0,
        )
        assert done, "Timed out waiting for K-Means + Timeline experiment"

        # Should transition to Results screen automatically
        assert win.stack.currentIndex() == MainWindow.PAGE_RESULTS
        assert win.configure_page._btn_start.isEnabled() is True

        # Verify Monitor captured progress and resource telemetry
        snap = win.service.snapshot()
        assert snap["state"] == "finished"
        assert snap["completed_tasks"] > 0

        # Verify Results screen populated summary cards, all 4 charts, and history table
        res_page = win.results_page
        assert res_page._exp_result is not None
        assert res_page._timeline_result is not None
        assert len(res_page._history_df) == 2  # experiment + timeline
        assert res_page._card_time._value.text() != "-"
        assert res_page._card_speedup._value.text() != "-"
        assert res_page._card_efficiency._value.text() != "-"
        assert res_page._chart_time.figure is not None
        assert res_page._chart_speedup.figure is not None
        assert res_page._chart_chunk.figure is not None
        assert res_page._chart_timeline.figure is not None

        # Verify CSV & PDF exports produce real files
        exp = win.exporter
        s_csv = exp.export_summary_csv(res_page._exp_result, tmp_path / "summary.csv")
        r_csv = exp.export_runs_csv(res_page._exp_result, tmp_path / "runs.csv")
        h_csv = exp.export_history_csv(res_page._history_df, tmp_path / "history.csv")
        tl_csvs = exp.export_timeline_csv(res_page._timeline_result, tmp_path / "tl")
        figs = build_all(res_page._exp_result["summary"], res_page._timeline_result)
        pdf_path = exp.export_pdf_report(tmp_path / "report.pdf", res_page._exp_result, figs)

        for p in [s_csv, r_csv, h_csv, *tl_csvs, pdf_path]:
            assert Path(p).exists() and Path(p).stat().st_size > 0

        # Verify persistence reload in a fresh MainWindow
        win2 = MainWindow(results_dir=results_dir)
        try:
            assert len(win2.results_page._history_df) == 2
            assert win2.results_page._exp_result is not None
            assert win2.results_page._timeline_result is not None
        finally:
            win2.close()
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()
        gc.collect()

    assert _wait_children_gone() == 0


def test_gui_graph_and_monte_carlo(qapp, tmp_path):
    win = MainWindow(results_dir=tmp_path / "results")
    try:
        # Graph Processing (PageRank)
        gr_cfg = ExperimentConfig(
            problem="graph",
            size=(120, 480),
            modes=("Sequential", "Multi-core"),
            workers=2,
            chunk_size=60,
            repetitions=1,
            graph_algorithm="pagerank",
            max_iter=30,
            experiments=("modes",),
        )
        win._on_start_experiment(gr_cfg, run_timeline_after=False)
        assert _pump_until(qapp, lambda: (not win.service.is_running) and (not win._poll_timer.isActive()), timeout=45.0)
        assert win.service.snapshot()["state"] == "finished"
        assert win.results_page._exp_result is not None

        # Monte Carlo Simulation
        mc_cfg = ExperimentConfig(
            problem="monte_carlo",
            size=20_000,
            modes=("Sequential", "Multi-core"),
            workers=2,
            chunk_size=5_000,
            repetitions=1,
            experiments=("modes",),
        )
        win._on_start_experiment(mc_cfg, run_timeline_after=False)
        assert _pump_until(qapp, lambda: (not win.service.is_running) and (not win._poll_timer.isActive()), timeout=45.0)
        assert win.service.snapshot()["state"] == "finished"
        assert len(win.results_page._history_df) == 2
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()
        gc.collect()

    assert _wait_children_gone() == 0


def test_gui_cancellation(qapp, tmp_path):
    win = MainWindow(results_dir=tmp_path / "results")
    try:
        # Large enough multi-rep grid so Stop fires before all runs finish
        cfg = ExperimentConfig(
            problem="kmeans",
            size=15_000,
            modes=("Sequential", "Multi-core"),
            workers=2,
            chunk_size=2_500,
            repetitions=6,
            max_iter=50,
            experiments=("modes", "chunks"),
            chunk_list=(1000, 2500, 5000, 10000),
        )
        win._on_start_experiment(cfg, run_timeline_after=False)
        # Let at least the first run start, then trigger Stop
        _pump_until(qapp, lambda: win.service.snapshot()["state"] == "running", timeout=10.0)
        time.sleep(0.25)
        win._on_stop_requested()

        assert _pump_until(qapp, lambda: (not win.service.is_running) and (not win._poll_timer.isActive()), timeout=45.0)
        snap = win.service.snapshot()
        assert snap["state"] == "cancelled"
        assert snap["done_runs"] < snap["total_runs"]
        assert win.configure_page._btn_start.isEnabled() is True
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()
        gc.collect()

    assert _wait_children_gone() == 0


@pytest.mark.skipif(not DASK_AVAILABLE, reason="Dask is not installed")
def test_gui_dask_distributed_and_timeline(qapp, tmp_path):
    win = MainWindow(results_dir=tmp_path / "results")
    try:
        cfg = ExperimentConfig(
            problem="monte_carlo",
            size=10_000,
            modes=("Sequential", "Multi-core", "Distributed"),
            workers=2,
            chunk_size=5_000,
            repetitions=1,
            experiments=("modes",),
        )
        win._on_start_experiment(cfg, run_timeline_after=False)
        assert _pump_until(qapp, lambda: (not win.service.is_running) and (not win._poll_timer.isActive()), timeout=60.0)
        snap = win.service.snapshot()
        assert snap["state"] == "finished"
        modes_run = set(win.results_page._exp_result["summary"]["mode"])
        assert {"Sequential", "Multi-core", "Distributed"}.issubset(modes_run)

        # Also test Dask timeline comparison
        win._on_start_timeline(cfg, "dask")
        assert _pump_until(qapp, lambda: (not win.service.is_running) and (not win._poll_timer.isActive()), timeout=60.0)
        assert win.service.snapshot()["state"] == "finished"
        assert win.results_page._timeline_result is not None
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()
        gc.collect()

    assert _wait_children_gone() == 0
