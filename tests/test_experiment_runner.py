
import pytest
import pandas as pd

from backend.common import (
    ExperimentConfig,
    ProgressTracker,
    MODES,
)
from backend.experiment_runner import (
    run_experiment,
    run_once,
    build_grids,
    add_speedup,
    summarize,
)


# =========================================================
# Helpers
# =========================================================

def make_config(problem, **overrides):
    size = (100, 500) if problem == "graph" else 100

    values = {
        "problem": problem,
        "size": size,
        "modes": ("Sequential",),
        "workers": 1,
        "chunk_size": 25,
        "strategy": "static",
        "balance": 0.0,
        "repetitions": 1,
        "seed": 42,
        "k": 3,
        "graph_algorithm": "bfs",
        "experiments": ("modes",),
        "worker_list": (1, 2),
        "chunk_list": (25, 50),
    }

    values.update(overrides)
    return ExperimentConfig(**values)


def make_run_row(mode="Sequential", time_s=2.0, workers=1):
    return {
        "problem": "kmeans",
        "experiment": "modes",
        "size": 100,
        "size_label": "100",
        "mode": mode,
        "workers": workers,
        "chunk": 25,
        "rep": 1,
        "time_s": time_s,
        "startup_s": 0.0,
        "overhead_s": 0.0,
        "mem_mb": 10.0,
        "cpu_pct": 50.0,
        "speedup": 1.0,
        "efficiency": 1.0,
        "quality": 0.0,
        "iterations": 1,
        "tasks": 1,
        "status": "ok",
    }


# =========================================================
# 1. Full Experiment Integration Tests
# =========================================================

@pytest.mark.parametrize(
    "problem",
    ["kmeans", "graph", "monte_carlo"],
)
def test_sequential_experiment(problem):
    config = make_config(problem)
    tracker = ProgressTracker()

    output = run_experiment(config, tracker)

    assert isinstance(output, dict)
    assert "runs" in output
    assert "summary" in output
    assert "config" in output

    assert len(output["runs"]) > 0
    assert tracker.snapshot()["state"] == "finished"


# =========================================================
# 2. Algorithm-Level Tests
# =========================================================

@pytest.mark.parametrize(
    "problem",
    ["kmeans", "graph", "monte_carlo"],
)
def test_run_once_sequential(problem):
    config = make_config(problem)

    result = run_once(
        cfg=config,
        mode="Sequential",
        size=config.size,
        workers=1,
        chunk=config.chunk_size,
    )

    assert isinstance(result, dict)
    assert "time_s" in result
    assert "result" in result
    assert result["time_s"] >= 0


# =========================================================
# 3. Graph Algorithm Tests
# =========================================================

@pytest.mark.parametrize(
    "algorithm",
    ["bfs", "shortest_path", "pagerank", "degree_centrality"],
)
def test_graph_algorithms(algorithm):
    config = make_config(
        "graph",
        graph_algorithm=algorithm,
    )

    result = run_once(
        cfg=config,
        mode="Sequential",
        size=config.size,
        workers=1,
        chunk=config.chunk_size,
    )

    assert isinstance(result, dict)
    assert "time_s" in result
    assert result["time_s"] >= 0


# =========================================================
# 4. Experiment Grid Tests
# =========================================================

@pytest.mark.parametrize(
    "experiment_kind",
    ["modes", "workers", "chunks"],
)
def test_build_grids(experiment_kind):
    config = make_config(
        "kmeans",
        experiments=(experiment_kind,),
    )

    grids = build_grids(config)

    assert isinstance(grids, dict)
    assert experiment_kind in grids
    assert isinstance(grids[experiment_kind], list)
    assert len(grids[experiment_kind]) > 0


# =========================================================
# 5. Speedup Tests
# =========================================================

def test_add_speedup():
    runs = pd.DataFrame([
        make_run_row(
            mode="Sequential",
            time_s=10.0,
            workers=1,
        ),
        make_run_row(
            mode="Multi-core",
            time_s=5.0,
            workers=2,
        ),
    ])

    result = add_speedup(runs)

    assert "speedup" in result.columns
    assert "efficiency" in result.columns

    assert result.iloc[1]["speedup"] == pytest.approx(2.0)
    assert result.iloc[1]["efficiency"] == pytest.approx(1.0)


# =========================================================
# 6. Summary Tests
# =========================================================


def test_summarize():
    runs = pd.DataFrame([
        make_run_row(time_s=2.0),
        make_run_row(time_s=4.0),
    ])

    summary = summarize(runs)

    assert not summary.empty

    # Check the aggregated execution time
    assert "time_mean" in summary.columns
    assert "time_std" in summary.columns

    # Mean of 2.0 and 4.0
    assert summary.iloc[0]["time_mean"] == pytest.approx(3.0)

    # Two successful runs
    assert summary.iloc[0]["runs"] == 2



# =========================================================
# 7. Configuration Validation
# =========================================================

def test_valid_configuration():
    config = make_config("kmeans")
    config.validate()


def test_invalid_problem():
    config = make_config("invalid_problem")

    with pytest.raises((ValueError, TypeError)):
        config.validate()


# =========================================================
# 8. Available Execution Modes
# =========================================================

def test_available_modes():
    assert "Sequential" in MODES
    assert "Multi-core" in MODES


# =========================================================
# 9. Progress Tracker
# =========================================================

def test_progress_tracker_completion():
    tracker = ProgressTracker()

    tracker.begin(total_runs=1)
    tracker.run_finished()
    tracker.finish("finished")

    assert tracker.snapshot()["state"] == "finished"
