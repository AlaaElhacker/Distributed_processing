"""Comprehensive requirements audit tests:
- Reference validation vs scikit-learn (K-Means) and NetworkX (Graph)
- Multiple K values, edge cases (uneven chunks, 1 worker, workers > chunks, tiny & max sizes)
- Real Dask LocalCluster worker failure & recovery (manual Kill One Worker + auto fault injection)
- GUI Kill One Worker button lifecycle & elapsed timer persistence across navigation
"""
from __future__ import annotations

import gc
import os
import time

os.environ.setdefault("QT_API", "pyside6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import networkx as nx
import numpy as np
import psutil
import pytest
from PySide6.QtWidgets import QApplication
from sklearn.cluster import KMeans

from backend.common import DASK_AVAILABLE, ExperimentConfig
from backend.graph import (
    gr_build_graph,
    gr_generate_graph,
    gr_run_distributed,
    gr_run_multicore,
    gr_run_sequential,
)
from backend.kmeans import (
    km_generate_dataset,
    km_pick_initial_centers,
    km_run_distributed,
    km_run_multicore,
    km_run_sequential,
)
from backend.monte_carlo import (
    mc_run_distributed,
    mc_run_multicore,
    mc_run_sequential,
)
from gui.main_window import MainWindow
from gui.styles.theme import apply_theme
from services.experiment_service import ExperimentService


# =====================================================================
# 1. K-Means vs scikit-learn + multiple K values
# =====================================================================
@pytest.mark.parametrize("k", [3, 5, 8])
def test_kmeans_matches_sklearn_across_k(k):
    data = km_generate_dataset(1500, n_features=2, n_clusters=k, seed=42)
    init = km_pick_initial_centers(data, k=k, seed=42)

    sk = KMeans(n_clusters=k, init=init, n_init=1, max_iter=100, tol=1e-4, algorithm="lloyd")
    sk.fit(data)

    seq = km_run_sequential(data, k=k, max_iter=100, tol=1e-4, seed=42)
    mc = km_run_multicore(data, k=k, n_workers=2, chunk_size=400, max_iter=100, tol=1e-4, seed=42)

    assert np.allclose(seq["result"]["centers"], mc["result"]["centers"])
    assert np.isclose(seq["result"]["inertia"], mc["result"]["inertia"])
    # Compare against scikit-learn (inertia & centers within convergence tolerance)
    assert np.isclose(seq["result"]["inertia"], sk.inertia_, rtol=1e-3)
    assert np.allclose(seq["result"]["centers"], sk.cluster_centers_, atol=1e-1)


@pytest.mark.skipif(not DASK_AVAILABLE, reason="Dask is not installed")
def test_kmeans_dask_matches_sklearn():
    data = km_generate_dataset(1200, n_features=2, n_clusters=5, seed=42)
    init = km_pick_initial_centers(data, k=5, seed=42)
    sk = KMeans(n_clusters=5, init=init, n_init=1, max_iter=100, tol=1e-4, algorithm="lloyd").fit(data)
    dk = km_run_distributed(data, k=5, n_workers=2, chunk_size=300, max_iter=100, tol=1e-4, seed=42)
    assert np.isclose(dk["result"]["inertia"], sk.inertia_, rtol=1e-3)
    assert np.allclose(dk["result"]["centers"], sk.cluster_centers_, atol=1e-1)


# =====================================================================
# 2. Graph algorithms vs NetworkX (BFS, Shortest Path, Degree, PageRank)
# =====================================================================
def _to_networkx(g):
    nx_g = nx.DiGraph() if g.directed else nx.Graph()
    nx_g.add_nodes_from(range(g.n))
    for u in range(g.n):
        a, b = g.out_indptr[u], g.out_indptr[u + 1]
        for idx in range(a, b):
            v = int(g.out_indices[idx])
            w = float(g.out_weights[idx])
            nx_g.add_edge(u, v, weight=w)
    return nx_g


def test_graph_matches_networkx_all_algorithms():
    g = gr_generate_graph(80, 320, directed=True, seed=42)
    nxg = _to_networkx(g)
    src = 0

    # BFS (exact)
    bfs_seq = gr_run_sequential(g, "bfs", params={"source": src})
    bfs_mc = gr_run_multicore(g, "bfs", n_workers=2, chunk_size=15, params={"source": src})
    nx_bfs = nx.single_source_shortest_path_length(nxg, src)
    expected_bfs = [nx_bfs.get(i, -1) for i in range(g.n)]
    assert bfs_seq["result"]["distances"] == expected_bfs
    assert bfs_mc["result"]["distances"] == expected_bfs

    # Shortest Path (exact)
    sp_seq = gr_run_sequential(g, "shortest_path", params={"source": src})
    sp_mc = gr_run_multicore(g, "shortest_path", n_workers=2, chunk_size=15, params={"source": src})
    nx_sp = nx.single_source_dijkstra_path_length(nxg, src, weight="weight")
    expected_sp = np.array([nx_sp.get(i, np.inf) for i in range(g.n)])
    assert np.allclose(sp_seq["result"]["distances"], expected_sp, equal_nan=True)
    assert np.allclose(sp_mc["result"]["distances"], expected_sp, equal_nan=True)

    # Degree Centrality (exact)
    deg_seq = gr_run_sequential(g, "degree_centrality")
    deg_mc = gr_run_multicore(g, "degree_centrality", n_workers=2, chunk_size=15)
    assert deg_seq["result"]["out_degree"] == [nxg.out_degree(i) for i in range(g.n)]
    assert deg_seq["result"]["in_degree"] == [nxg.in_degree(i) for i in range(g.n)]
    assert deg_mc["result"]["out_degree"] == deg_seq["result"]["out_degree"]
    assert deg_mc["result"]["in_degree"] == deg_seq["result"]["in_degree"]

    # PageRank (within 1e-6 vs NetworkX)
    pr_params = {"damping": 0.85, "tol": 1e-10, "max_iter": 300}
    pr_seq = gr_run_sequential(g, "pagerank", params=pr_params)
    pr_mc = gr_run_multicore(g, "pagerank", n_workers=2, chunk_size=20, params=pr_params)
    nx_pr = nx.pagerank(nxg, alpha=0.85, tol=1e-10, max_iter=300, weight=None)
    expected_pr = np.array([nx_pr[i] for i in range(g.n)])
    assert np.allclose(pr_seq["result"]["pagerank"], expected_pr, atol=1e-6)
    assert np.allclose(pr_mc["result"]["pagerank"], expected_pr, atol=1e-6)


@pytest.mark.skipif(not DASK_AVAILABLE, reason="Dask is not installed")
def test_graph_dask_pagerank_matches_networkx():
    g = gr_generate_graph(80, 320, directed=True, seed=42)
    nxg = _to_networkx(g)
    pr_params = {"damping": 0.85, "tol": 1e-10, "max_iter": 300}
    pr_dk = gr_run_distributed(g, "pagerank", n_workers=2, chunk_size=20, params=pr_params)
    nx_pr = nx.pagerank(nxg, alpha=0.85, tol=1e-10, max_iter=300, weight=None)
    expected_pr = np.array([nx_pr[i] for i in range(g.n)])
    assert np.allclose(pr_dk["result"]["pagerank"], expected_pr, atol=1e-6)


# =====================================================================
# 3. Edge Cases (uneven chunks, 1 worker, workers > chunks, tiny & max sizes)
# =====================================================================
def test_edge_cases_uneven_single_worker_more_workers_tiny():
    # Tiny dataset + uneven chunk + 1 worker + workers > chunks (K-Means)
    tiny_km = km_generate_dataset(10, n_features=2, n_clusters=2, seed=42)
    seq = km_run_sequential(tiny_km, k=2, seed=42)
    mc_uneven = km_run_multicore(tiny_km, k=2, n_workers=1, chunk_size=3, seed=42)
    mc_more_w = km_run_multicore(tiny_km, k=2, n_workers=4, chunk_size=6, seed=42)  # 2 chunks < 4 workers
    assert np.allclose(seq["result"]["centers"], mc_uneven["result"]["centers"])
    assert np.allclose(seq["result"]["centers"], mc_more_w["result"]["centers"])

    # Tiny Monte Carlo + uneven chunks + workers > chunks
    mc_seq_17 = mc_run_sequential(50, chunk_size=17, seed=42)
    mc_par_17 = mc_run_multicore(50, n_workers=1, chunk_size=17, seed=42)
    assert mc_seq_17["result"] == mc_par_17["result"]

    mc_seq_30 = mc_run_sequential(50, chunk_size=30, seed=42)
    mc_par_30 = mc_run_multicore(50, n_workers=4, chunk_size=30, seed=42)  # 2 chunks < 4 workers
    assert mc_seq_30["result"] == mc_par_30["result"]
    assert mc_par_30["result"]["n_simulations"] == 50

    # Tiny Graph + uneven chunks + 1 worker + workers > chunks
    tiny_g = gr_generate_graph(6, 10, directed=False, seed=42)
    deg_seq = gr_run_sequential(tiny_g, "degree_centrality")
    deg_1w = gr_run_multicore(tiny_g, "degree_centrality", n_workers=1, chunk_size=2)
    deg_4w = gr_run_multicore(tiny_g, "degree_centrality", n_workers=4, chunk_size=4)
    assert deg_seq["result"]["out_degree"] == deg_1w["result"]["out_degree"] == deg_4w["result"]["out_degree"]


# =====================================================================
# 4. Real Dask Worker Failure & Automatic Recovery Tests
# =====================================================================
@pytest.mark.skipif(not DASK_AVAILABLE, reason="Dask is not installed")
@pytest.mark.parametrize(
    "problem,size,chunk_size,extra",
    [
        ("kmeans", 150_000, 10_000, {"k": 5, "max_iter": 15}),
        ("monte_carlo", 3_000_000, 150_000, {}),
        ("graph", (40_000, 200_000), 10_000, {"graph_algorithm": "pagerank", "max_iter": 15}),
    ],
)
def test_dask_real_worker_failure_and_recovery(problem, size, chunk_size, extra):
    cfg = ExperimentConfig(
        problem=problem,
        size=size,
        modes=("Sequential", "Distributed"),
        workers=2,
        chunk_size=chunk_size,
        repetitions=1,
        seed=42,
        experiments=("modes",),
        inject_fault=True,
        fault_threshold_pct=55,
        **extra,
    )
    svc = ExperimentService()
    svc.start(cfg)
    assert svc.wait(timeout=90.0), "Timed out waiting for fault-tolerant Dask experiment"

    snap = svc.snapshot()
    assert snap["state"] == "finished", f"Expected finished, got {snap['state']}: {snap['error']}"
    assert snap["fault_injected"] is True
    assert snap["fault_verified"].startswith("verified"), f"Verification failed: {snap['fault_verified']}"
    events_text = "\n".join(msg for _, msg in snap["events"])
    assert "FAULT INJECTED" in events_text
    assert "Dask detected worker loss" in events_text
    assert "RECOVERY VERIFIED" in events_text


# =====================================================================
# 5. GUI Fault Tolerance & Navigation Timer Persistence
# =====================================================================
@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    return app


def _pump_until(app, predicate, timeout: float = 60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.05)
    app.processEvents()
    return predicate()


def test_gui_elapsed_timer_persists_across_navigation(qapp, tmp_path):
    win = MainWindow(results_dir=tmp_path / "results")
    try:
        cfg = ExperimentConfig(
            problem="kmeans",
            size=10_000,
            modes=("Sequential", "Multi-core"),
            workers=2,
            chunk_size=2_500,
            repetitions=2,
            max_iter=30,
            experiments=("modes",),
        )
        win._on_start_experiment(cfg, run_timeline_after=False)
        assert _pump_until(qapp, lambda: win.service.snapshot()["elapsed"] >= 0.25, timeout=15.0)
        t1 = win.service.snapshot()["elapsed"]
        assert not win.monitor_page._btn_kill_worker.isEnabled()

        # Navigate away to Configure and Results, then return to Monitor
        win.navigate_to(MainWindow.PAGE_CONFIGURE)
        qapp.processEvents()
        time.sleep(0.25)
        win.navigate_to(MainWindow.PAGE_RESULTS)
        qapp.processEvents()
        time.sleep(0.25)
        win.navigate_to(MainWindow.PAGE_MONITOR)
        qapp.processEvents()

        t2 = win.service.snapshot()["elapsed"]
        assert t2 > t1, f"Elapsed time reset or stopped on navigation: t1={t1}, t2={t2}"

        assert _pump_until(qapp, lambda: (not win.service.is_running) and (not win._poll_timer.isActive()), timeout=45.0)
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()
        gc.collect()


@pytest.mark.skipif(not DASK_AVAILABLE, reason="Dask is not installed")
def test_gui_manual_kill_one_worker_button_and_recovery(qapp, tmp_path):
    win = MainWindow(results_dir=tmp_path / "results")
    try:
        # ConfigurePage fault injection checkbox defaults to False
        assert win.configure_page._chk_inject_fault.isChecked() is False

        cfg = ExperimentConfig(
            problem="monte_carlo",
            size=4_000_000,
            modes=("Sequential", "Distributed"),
            workers=2,
            chunk_size=200_000,
            repetitions=1,
            experiments=("modes",),
        )
        win._on_start_experiment(cfg, run_timeline_after=False)

        # Wait until the Distributed phase exposes a killable Dask cluster
        ready = _pump_until(qapp, lambda: win.monitor_page._btn_kill_worker.isEnabled(), timeout=45.0)
        assert ready, "Kill One Worker button did not become enabled during Dask run"

        # Click the GUI Kill One Worker button
        win.monitor_page._btn_kill_worker.click()
        qapp.processEvents()
        assert not win.monitor_page._btn_kill_worker.isEnabled()

        done = _pump_until(
            qapp,
            lambda: (not win.service.is_running) and (not win._poll_timer.isActive()),
            timeout=60.0,
        )
        assert done, "Timed out waiting for recovery after Kill One Worker click"

        snap = win.service.snapshot()
        assert snap["state"] == "finished"
        assert snap["fault_injected"] is True
        assert snap["fault_verified"].startswith("verified")
        log_text = win.monitor_page._log_box.toPlainText()
        assert "FAULT INJECTED" in log_text
        assert "RECOVERY VERIFIED" in log_text
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()
        gc.collect()
