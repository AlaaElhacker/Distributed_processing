
from backend.kmeans import (
    km_generate_dataset,
    km_run_sequential,
)


def test_kmeans_sequential():
    # Generate a small dataset for testing
    data = km_generate_dataset(
        n_points=1000,
        n_features=2,
        n_clusters=3,
        seed=42
    )

    # Run K-Means sequentially
    result = km_run_sequential(
        data,
        k=3,
        max_iter=100,
        seed=42
    )

    # Basic checks
    assert result["status"] == "completed"
    assert len(result["result"]["centers"]) == 3
    assert sum(result["result"]["cluster_sizes"]) == 1000
    assert result["metrics"]["execution_time"] > 0

    print("Sequential K-Means test passed!")
    print("Execution time:", result["metrics"]["execution_time"])
    print("Cluster sizes:", result["result"]["cluster_sizes"])
    print("Inertia:", result["result"]["inertia"])



from backend.kmeans import km_run_multicore


def test_kmeans_multicore():
    data = km_generate_dataset(
        n_points=1000,
        n_features=2,
        n_clusters=3,
        seed=42
    )

    result = km_run_multicore(
        data,
        k=3,
        n_workers=2,
        chunk_size=250,
        max_iter=100,
        seed=42
    )

    assert result["status"] == "completed"
    assert len(result["result"]["centers"]) == 3
    assert sum(result["result"]["cluster_sizes"]) == 1000

    print("\nMulticore K-Means test passed!")
    print("Execution time:", result["metrics"]["execution_time"])
    print("Completed tasks:", result["worker_info"]["completed_tasks"])
    print("Cluster sizes:", result["result"]["cluster_sizes"])
    print("Inertia:", result["result"]["inertia"])

import tempfile
from pathlib import Path

import numpy as np

from backend.kmeans import (
    km_validate_dataset,
    km_validate_run_parameters,
    km_generate_dataset,
    km_load_dataset,
    km_split_into_chunks,
    km_pick_initial_centers,
    km_process_chunk,
    km_run_task,
    km_combine_partials,
    km_has_converged,
    km_final_metrics,
    km_run_sequential,
    km_run_multicore,
    km_flatten_result,
    km_run_benchmark_setting,
    km_save_benchmark_results,
    km_run_distributed,
)

# --------------------------------------------------
# Test 1: Dataset Generation
# --------------------------------------------------

def test_dataset_generation():
    data = km_generate_dataset(
        n_points=1000,
        n_features=2,
        n_clusters=3,
        seed=42
    )

    assert data.shape == (1000, 2)
    assert data.dtype == np.float64
    assert np.isfinite(data).all()

    print("[PASS] Dataset Generation")


# --------------------------------------------------
# Test 2: Dataset Validation
# --------------------------------------------------

def test_dataset_validation():
    data = np.array([[1, 2], [3, 4], [5, 6]])

    validated = km_validate_dataset(data, k=2)

    assert validated.shape == (3, 2)
    assert validated.flags["C_CONTIGUOUS"]

    try:
        km_validate_dataset(np.array([1, 2, 3]), k=2)
        assert False, "Invalid 1D dataset was accepted"
    except ValueError:
        pass

    try:
        km_validate_dataset(np.array([[1, np.nan]]), k=1)
        assert False, "NaN dataset was accepted"
    except ValueError:
        pass

    print("[PASS] Dataset Validation")


# --------------------------------------------------
# Test 3: Run Parameters Validation
# --------------------------------------------------

def test_run_parameters():
    km_validate_run_parameters(
        n_workers=2,
        chunk_size=100,
        max_iter=50,
        tol=0.0001
    )

    try:
        km_validate_run_parameters(n_workers=0)
        assert False, "Invalid workers were accepted"
    except ValueError:
        pass

    print("[PASS] Run Parameters Validation")


# --------------------------------------------------
# Test 4: Dataset Loading
# --------------------------------------------------

def test_dataset_loading():
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "dataset.csv"

        np.savetxt(
            path,
            np.array([[1, 2], [3, 4], [5, 6]]),
            delimiter=",",
            header="x,y",
            comments=""
        )

        data = km_load_dataset(
            path,
            delimiter=",",
            skip_header=True
        )

        assert data.shape == (3, 2)
        assert np.isfinite(data).all()

    print("[PASS] Dataset Loading")


# --------------------------------------------------
# Test 5: Chunk Splitting
# --------------------------------------------------

def test_chunk_splitting():
    data = np.arange(100).reshape(50, 2)

    chunks = km_split_into_chunks(data, chunk_size=10)

    assert len(chunks) == 5
    assert sum(len(chunk) for chunk in chunks) == 50

    print("[PASS] Chunk Splitting")


# --------------------------------------------------
# Test 6: Initial Centers
# --------------------------------------------------

def test_initial_centers():
    data = km_generate_dataset(1000, 2, 3, seed=42)

    centers = km_pick_initial_centers(data, k=3, seed=42)

    assert centers.shape == (3, 2)
    assert np.isfinite(centers).all()

    print("[PASS] Initial Centers")


# --------------------------------------------------
# Test 7: Chunk Processing
# --------------------------------------------------

def test_chunk_processing():
    data = np.array([
        [0.0, 0.0],
        [0.2, 0.1],
        [10.0, 10.0],
        [10.2, 10.1]
    ])

    centers = np.array([
        [0.0, 0.0],
        [10.0, 10.0]
    ])

    sums, counts, inertia = km_process_chunk(data, centers)

    assert counts.sum() == 4
    assert len(counts) == 2
    assert inertia >= 0
    assert sums.shape == (2, 2)

    print("[PASS] Chunk Processing")


# --------------------------------------------------
# Test 8: Run Task
# --------------------------------------------------

def test_run_task():
    data = np.array([[0.0, 0.0], [1.0, 1.0]])
    centers = np.array([[0.0, 0.0]])

    result = km_run_task(data, centers)

    assert len(result) == 4
    assert result[1].sum() == 2
    assert result[3] >= 0

    print("[PASS] Run Task")


# --------------------------------------------------
# Test 9: Combine Partial Results
# --------------------------------------------------

def test_combine_partials():
    data = np.array([[0.0, 0.0], [2.0, 2.0]])
    centers = np.array([[0.0, 0.0]])

    partial = km_run_task(data, centers)

    new_centers, inertia, counts = km_combine_partials(
        [partial],
        centers
    )

    assert np.allclose(new_centers, [[1.0, 1.0]])
    assert counts.tolist() == [2]
    assert inertia >= 0

    print("[PASS] Combine Partial Results")


# --------------------------------------------------
# Test 10: Convergence
# --------------------------------------------------

def test_convergence():
    old_centers = np.array([[1.0, 1.0]])
    new_centers = np.array([[1.000001, 1.000001]])

    result = km_has_converged(
        old_centers,
        new_centers,
        tol=0.0001,
        data_variance=10.0
    )

    assert isinstance(result, (bool, np.bool_))

    print("[PASS] Convergence Check")


# --------------------------------------------------
# Test 11: Final Metrics
# --------------------------------------------------

def test_final_metrics():
    data = np.array([[0.0, 0.0], [1.0, 1.0]])
    centers = np.array([[0.0, 0.0]])

    partial = km_run_task(data, centers)

    inertia, counts = km_final_metrics([partial], centers)

    assert inertia >= 0
    assert counts.sum() == 2

    print("[PASS] Final Metrics")


# --------------------------------------------------
# Test 12: Sequential Execution
# --------------------------------------------------

def test_sequential():
    data = km_generate_dataset(1000, 2, 3, seed=42)

    result = km_run_sequential(
        data,
        k=3,
        max_iter=100,
        seed=42
    )

    assert result["status"] == "completed"
    assert len(result["result"]["centers"]) == 3
    assert sum(result["result"]["cluster_sizes"]) == 1000
    assert result["metrics"]["execution_time"] > 0

    print("[PASS] Sequential Execution")


# --------------------------------------------------
# Test 13: Multiprocessing Execution
# --------------------------------------------------

def test_multicore():
    data = km_generate_dataset(1000, 2, 3, seed=42)

    result = km_run_multicore(
        data,
        k=3,
        n_workers=2,
        chunk_size=250,
        max_iter=100,
        seed=42
    )

    assert result["status"] == "completed"
    assert len(result["result"]["centers"]) == 3
    assert sum(result["result"]["cluster_sizes"]) == 1000
    assert result["worker_info"]["completed_tasks"] > 0

    print("[PASS] Multiprocessing Execution")


# --------------------------------------------------
# Test 14: Result Flattening
# --------------------------------------------------

def test_result_flattening():
    data = km_generate_dataset(1000, 2, 3, seed=42)
    result = km_run_sequential(data, k=3)

    record = km_flatten_result(
        "test_experiment",
        1,
        result
    )

    assert record["experiment"] == "test_experiment"
    assert record["mode"] == "sequential"
    assert record["n_points"] == 1000

    print("[PASS] Result Flattening")


# --------------------------------------------------
# Test 15: Benchmarking
# --------------------------------------------------

def test_benchmarking():
    data = km_generate_dataset(500, 2, 3, seed=42)

    records = km_run_benchmark_setting(
        data,
        k=3,
        experiment="test",
        repetitions=1,
        worker_counts=(2,),
        chunk_sizes=(100,),
        include_dask=False
    )

    assert len(records) == 2
    assert records[0]["mode"] == "sequential"
    assert records[1]["mode"] == "multicore"

    with tempfile.TemporaryDirectory() as temp_dir:
        prefix = Path(temp_dir) / "kmeans_test"

        runs_path, summary_path = km_save_benchmark_results(
            records,
            output_prefix=str(prefix)
        )

        assert Path(runs_path).exists()
        assert Path(summary_path).exists()

    print("[PASS] Benchmarking and CSV Export")


# --------------------------------------------------
# Test 16: Dask Distributed
# --------------------------------------------------

def test_distributed():
    try:
        from dask.distributed import Client, LocalCluster
    except ImportError:
        print("[SKIP] Dask Distributed is not installed")
        return

    data = km_generate_dataset(500, 2, 3, seed=42)

    result = km_run_distributed(
        data,
        k=3,
        n_workers=2,
        chunk_size=100,
        max_iter=100,
        seed=42,
        retries=1
    )

    assert result["status"] == "completed"
    assert len(result["result"]["centers"]) == 3
    assert sum(result["result"]["cluster_sizes"]) == 500

    print("[PASS] Dask Distributed")


# --------------------------------------------------
# Run All Tests
# --------------------------------------------------

def run_all_tests():
    tests = [
        test_dataset_generation,
        test_dataset_validation,
        test_run_parameters,
        test_dataset_loading,
        test_chunk_splitting,
        test_initial_centers,
        test_chunk_processing,
        test_run_task,
        test_combine_partials,
        test_convergence,
        test_final_metrics,
        test_sequential,
        test_multicore,
        test_result_flattening,
        test_benchmarking,
        test_distributed,
        test_kmeans_sequential,
        test_kmeans_multicore
    ]

    passed = 0
    failed = 0

    print("\n========== K-MEANS TEST SUITE ==========\n")

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as error:
            failed += 1
            print(f"[FAIL] {test.__name__}: {error}")

    print("\n========== TEST SUMMARY ==========")
    print("Passed:", passed)
    print("Failed:", failed)
    print("Total:", len(tests))


if __name__ == "__main__":
    run_all_tests()

    