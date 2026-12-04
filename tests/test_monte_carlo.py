
import numpy as np
import pytest

from backend.monte_carlo import (
    DASK_AVAILABLE,
    mc_full_params,
    mc_validate_params,
    mc_simulate_returns,
    mc_make_tasks,
    mc_merge_stats,
    mc_run_sequential,
    mc_run_multicore,
    mc_run_distributed,
)


def test_default_parameters():
    params = mc_full_params()

    assert len(params["weights"]) == 4
    assert np.isclose(sum(params["weights"]), 1.0)


def test_invalid_weights():
    params = mc_full_params()
    params["weights"] = [0.5, 0.3, 0.3, 0.1]

    with pytest.raises(ValueError):
        mc_validate_params(params)


def test_invalid_correlation_shape():
    params = mc_full_params()
    params["correlation"] = [[1, 0], [0, 1]]

    with pytest.raises(ValueError):
        mc_validate_params(params)


def test_invalid_sigma():
    params = mc_full_params()
    params["sigma"] = [0.2, -0.1, 0.3, 0.1]

    with pytest.raises(ValueError):
        mc_validate_params(params)


def test_simulation_output():
    params = mc_full_params()

    returns = mc_simulate_returns(
        1000,
        42,
        params
    )

    assert len(returns) == 1000
    assert np.all(np.isfinite(returns))


def test_simulation_reproducibility():
    params = mc_full_params()

    first = mc_simulate_returns(500, 42, params)
    second = mc_simulate_returns(500, 42, params)

    np.testing.assert_array_equal(first, second)


def test_invalid_simulation_count():
    params = mc_full_params()

    with pytest.raises(ValueError):
        mc_simulate_returns(0, 42, params)


def test_task_generation():
    tasks = mc_make_tasks(
        n_simulations=1050,
        chunk_size=500,
        seed=42
    )

    sizes = [size for size, _ in tasks]

    assert sizes == [500, 500, 50]
    assert sum(sizes) == 1050


def test_task_seeds_are_unique():
    tasks = mc_make_tasks(1000, 100, 42)

    seeds = [
        tuple(seed.generate_state(4))
        for _, seed in tasks
    ]

    assert len(seeds) == len(set(seeds))


def test_merge_statistics():
    params = mc_full_params()

    returns = np.array([
        -0.20, -0.10, -0.05, 0.02, 0.05,
        0.08, 0.10, 0.12, 0.15, 0.20
    ])

    stats = mc_merge_stats([returns], params)

    assert stats["n_simulations"] == 10
    assert np.isclose(stats["mean_return"], np.mean(returns))
    assert np.isclose(stats["std_return"], np.std(returns))
    assert np.isclose(
        stats["probability_of_loss"],
        np.mean(returns < 0)
    )
    assert np.isclose(stats["worst_case_return"], -0.20)
    assert np.isclose(stats["best_case_return"], 0.20)


def test_sequential_execution():
    result = mc_run_sequential(
        n_simulations=2000,
        chunk_size=500,
        seed=42
    )

    assert result["status"] == "completed"
    assert result["algorithm"] == "monte_carlo"
    assert result["execution_mode"] == "sequential"
    assert result["result"]["n_simulations"] == 2000
    assert result["worker_info"]["completed_tasks"] == 4


def test_sequential_reproducibility():
    first = mc_run_sequential(
        n_simulations=1000,
        chunk_size=500,
        seed=42
    )

    second = mc_run_sequential(
        n_simulations=1000,
        chunk_size=500,
        seed=42
    )

    assert first["result"] == second["result"]


def test_multicore_execution():
    result = mc_run_multicore(
        n_simulations=2000,
        n_workers=2,
        chunk_size=500,
        seed=42
    )

    assert result["status"] == "completed"
    assert result["execution_mode"] == "multiprocessing"
    assert result["result"]["n_simulations"] == 2000
    assert result["worker_info"]["completed_tasks"] == 4


def test_multicore_matches_sequential():
    sequential = mc_run_sequential(
        n_simulations=2000,
        chunk_size=500,
        seed=42
    )

    multicore = mc_run_multicore(
        n_simulations=2000,
        n_workers=2,
        chunk_size=500,
        seed=42
    )

    assert sequential["result"] == multicore["result"]


def test_invalid_worker_count():
    with pytest.raises(ValueError):
        mc_run_multicore(
            n_simulations=1000,
            n_workers=0
        )


@pytest.mark.skipif(
    not DASK_AVAILABLE,
    reason="Dask Distributed is not installed"
)
def test_dask_execution():
    result = mc_run_distributed(
        n_simulations=1000,
        n_workers=2,
        chunk_size=500,
        seed=42
    )

    assert result["status"] == "completed"
    assert result["execution_mode"] == "dask"
    assert result["result"]["n_simulations"] == 1000


@pytest.mark.skipif(
    not DASK_AVAILABLE,
    reason="Dask Distributed is not installed"
)
def test_dask_matches_sequential():
    sequential = mc_run_sequential(
        n_simulations=1000,
        chunk_size=500,
        seed=42
    )

    distributed = mc_run_distributed(
        n_simulations=1000,
        n_workers=2,
        chunk_size=500,
        seed=42
    )

    assert sequential["result"] == distributed["result"]
