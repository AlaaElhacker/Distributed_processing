
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from backend.scheduler import (
    DASK_AVAILABLE,
    _assign_static,
    make_scheduler,
    worker_report,
    compare_scheduling,
    export_scheduling_csv,
)
from backend.monte_carlo import mc_full_params


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def make_mc_tasks(n_tasks=4, chunk_size=100):
    params = mc_full_params()
    seeds = np.random.SeedSequence(42).spawn(n_tasks)

    tasks = []

    for i, seed in enumerate(seeds):
        tasks.append({
            "task_id": f"task_{i}",
            "algorithm": "monte_carlo",
            "cost": chunk_size,
            "args": (chunk_size, seed, params),
        })

    return tasks


# --------------------------------------------------
# 1. Static assignment tests
# --------------------------------------------------

def test_static_assignment():
    tasks = [
        {"task_id": f"task_{i}", "cost": 10}
        for i in range(8)
    ]

    buckets = _assign_static(
        tasks,
        n_workers=2,
        balance=False
    )

    assert len(buckets) == 2
    assert len(buckets[0]) == 4
    assert len(buckets[1]) == 4


def test_static_assignment_balanced():
    tasks = [
        {"task_id": "task_1", "cost": 10},
        {"task_id": "task_2", "cost": 50},
        {"task_id": "task_3", "cost": 20},
        {"task_id": "task_4", "cost": 40},
    ]

    buckets = _assign_static(
        tasks,
        n_workers=2,
        balance=True
    )

    loads = [
        sum(task["cost"] for task in bucket)
        for bucket in buckets
    ]

    assert len(buckets) == 2
    assert max(loads) - min(loads) <= 20


def test_static_assignment_preserves_all_tasks():
    tasks = [
        {"task_id": f"task_{i}", "cost": i + 1}
        for i in range(10)
    ]

    buckets = _assign_static(tasks, 3, False)

    assigned_ids = [
        task["task_id"]
        for bucket in buckets
        for task in bucket
    ]

    assert sorted(assigned_ids) == sorted(
        task["task_id"] for task in tasks
    )


# --------------------------------------------------
# 2. Scheduler creation and validation
# --------------------------------------------------

def test_make_multicore_scheduler():
    scheduler = make_scheduler(
        "multicore",
        n_workers=2
    )

    assert scheduler.backend == "multicore"
    assert scheduler.n_workers == 2


def test_make_dask_scheduler():
    if not DASK_AVAILABLE:
        pytest.skip("Dask Distributed is not installed")

    scheduler = make_scheduler(
        "dask",
        n_workers=2
    )

    assert scheduler.backend == "dask"


def test_invalid_backend():
    with pytest.raises(ValueError):
        make_scheduler("invalid")


def test_invalid_strategy():
    with pytest.raises(ValueError):
        make_scheduler(
            "multicore",
            strategy="invalid"
        )


def test_invalid_worker_count():
    with pytest.raises(ValueError):
        make_scheduler(
            "multicore",
            n_workers=0
        )


def test_negative_retries():
    with pytest.raises(ValueError):
        make_scheduler(
            "multicore",
            retries=-1
        )


# --------------------------------------------------
# 3. Multicore execution
# --------------------------------------------------

def test_multicore_execution():
    tasks = make_mc_tasks(n_tasks=4, chunk_size=100)

    with make_scheduler(
        "multicore",
        n_workers=2,
        strategy="dynamic"
    ) as scheduler:

        results = scheduler.run_batch(tasks)

        assert len(results) == 4
        assert all(result is not None for result in results)

    timeline = scheduler.timeline()

    assert len(timeline) == 4
    assert all(timeline["status"] == "completed")
    assert scheduler.elapsed > 0
    assert scheduler.startup_time >= 0


def test_multicore_static_execution():
    tasks = make_mc_tasks(n_tasks=4, chunk_size=100)

    with make_scheduler(
        "multicore",
        n_workers=2,
        strategy="static"
    ) as scheduler:

        results = scheduler.run_batch(tasks)

    assert len(results) == 4
    assert all(result is not None for result in results)

    timeline = scheduler.timeline()

    assert len(timeline) == 4
    assert all(timeline["status"] == "completed")


def test_multicore_results_are_correct():
    tasks = make_mc_tasks(n_tasks=3, chunk_size=100)

    with make_scheduler(
        "multicore",
        n_workers=2
    ) as scheduler:

        results = scheduler.run_batch(tasks)

    for result, task in zip(results, tasks):
        assert len(result) == task["args"][0]
        assert np.all(np.isfinite(result))

def test_results_preserve_task_order():

    sizes = [80, 120, 160]

    tasks = make_mc_tasks(
        n_tasks=3,
        chunk_size=100
    )

    # Give each task a different simulation count
    for task, size in zip(tasks, sizes):
        _, seed_state, params = task["args"]
        task["args"] = (size, seed_state, params)

        if "cost" in task:
            task["cost"] = size

    with make_scheduler(
        "multicore",
        n_workers=2
    ) as scheduler:

        results = scheduler.run_batch(tasks)

    # Verify that results preserve the original task order
    assert [len(result) for result in results] == sizes

# --------------------------------------------------
# 4. Retry and failure handling
# --------------------------------------------------

def test_task_retry_after_failure():
    tasks = make_mc_tasks(n_tasks=2, chunk_size=100)

    with make_scheduler(
        "multicore",
        n_workers=2,
        retries=1,
        fail_ids=["task_0"]
    ) as scheduler:

        results = scheduler.run_batch(tasks)

    assert all(result is not None for result in results)

    timeline = scheduler.timeline()

    failed_attempts = timeline[
        (timeline["task_id"] == "task_0") &
        (timeline["status"] == "failed")
    ]

    successful_attempts = timeline[
        (timeline["task_id"] == "task_0") &
        (timeline["status"] == "completed")
    ]

    assert len(failed_attempts) == 1
    assert len(successful_attempts) == 1


def test_task_failure_without_retry():
    tasks = make_mc_tasks(n_tasks=2, chunk_size=100)

    with make_scheduler(
        "multicore",
        n_workers=2,
        retries=0,
        fail_ids=["task_0"]
    ) as scheduler:

        results = scheduler.run_batch(tasks)

    assert results[0] is None
    assert results[1] is not None

    timeline = scheduler.timeline()

    assert (timeline["status"] == "failed").sum() == 1


# --------------------------------------------------
# 5. Timeline and worker report
# --------------------------------------------------

def test_timeline_columns():
    tasks = make_mc_tasks(n_tasks=3, chunk_size=100)

    with make_scheduler(
        "multicore",
        n_workers=2
    ) as scheduler:

        scheduler.run_batch(tasks)

    timeline = scheduler.timeline()

    expected_columns = {
        "task_id",
        "algorithm",
        "attempt",
        "worker_id",
        "start",
        "end",
        "duration",
        "status",
        "error",
    }

    assert expected_columns.issubset(set(timeline.columns))


def test_worker_report():
    tasks = make_mc_tasks(n_tasks=4, chunk_size=100)

    with make_scheduler(
        "multicore",
        n_workers=2
    ) as scheduler:

        scheduler.run_batch(tasks)

    timeline = scheduler.timeline()

    per_worker, summary = worker_report(
        timeline,
        n_workers=2,
        makespan=scheduler.elapsed
    )

    assert isinstance(per_worker, pd.DataFrame)
    assert summary["tasks"] == 4
    assert summary["completed"] == 4
    assert summary["permanently_failed"] == 0
    assert summary["makespan_s"] > 0


# --------------------------------------------------
# 6. Comparison and CSV export
# --------------------------------------------------

def test_compare_scheduling():
    tasks = make_mc_tasks(n_tasks=3, chunk_size=100)

    runs = {}

    for strategy in ["static", "dynamic"]:
        with make_scheduler(
            "multicore",
            n_workers=2,
            strategy=strategy
        ) as scheduler:

            scheduler.run_batch(tasks)

        runs[strategy] = {
            "summary": {
                "backend": scheduler.backend,
                "strategy": scheduler.strategy,
                "balanced": scheduler.balance,
                "makespan_s": scheduler.elapsed,
                "imbalance_ratio": 1.0,
                "avg_utilization": 0.5,
                "max_idle_s": 0.1,
                "tasks": 3,
                "completed": 3,
                "failed_attempts": 0,
                "permanently_failed": 0,
            }
        }

    comparison = compare_scheduling(runs)

    assert len(comparison) == 2
    assert "makespan_s" in comparison.columns
    assert set(comparison["strategy"]) == {"static", "dynamic"}


def test_export_scheduling_csv(tmp_path):
    tasks = make_mc_tasks(n_tasks=3, chunk_size=100)

    runs = {}

    with make_scheduler(
        "multicore",
        n_workers=2
    ) as scheduler:

        scheduler.run_batch(tasks)

    timeline = scheduler.timeline()

    per_worker, summary = worker_report(
        timeline,
        n_workers=2,
        makespan=scheduler.elapsed
    )

    runs["multicore"] = {
        "timeline": timeline,
        "per_worker": per_worker,
        "summary": {
            **summary,
            "backend": scheduler.backend,
            "strategy": scheduler.strategy,
            "balanced": scheduler.balance,
        }
    }

    prefix = str(tmp_path / "scheduling")

    files = export_scheduling_csv(
        runs,
        prefix=prefix
    )

    for file in files:
        assert Path(file).exists()


# --------------------------------------------------
# 7. Dask execution
# --------------------------------------------------

@pytest.mark.skipif(
    not DASK_AVAILABLE,
    reason="Dask Distributed is not installed"
)
def test_dask_execution():
    tasks = make_mc_tasks(n_tasks=4, chunk_size=100)

    with make_scheduler(
        "dask",
        n_workers=2,
        strategy="dynamic"
    ) as scheduler:

        results = scheduler.run_batch(tasks)

    assert len(results) == 4
    assert all(result is not None for result in results)

    timeline = scheduler.timeline()

    assert len(timeline) == 4
    assert all(timeline["status"] == "completed")


@pytest.mark.skipif(
    not DASK_AVAILABLE,
    reason="Dask Distributed is not installed"
)
def test_dask_static_execution():
    tasks = make_mc_tasks(n_tasks=4, chunk_size=100)

    with make_scheduler(
        "dask",
        n_workers=2,
        strategy="static"
    ) as scheduler:

        results = scheduler.run_batch(tasks)

    assert len(results) == 4
    assert all(result is not None for result in results)
