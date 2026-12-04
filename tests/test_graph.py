
import numpy as np
import pytest

from backend.graph import (
    gr_build_graph,
    gr_run_sequential,
    gr_run_multicore,
    gr_run_distributed,
    DASK_AVAILABLE,
)


@pytest.fixture
def sample_graph():
    # Directed graph:
    # 0 -> 1 (2)
    # 0 -> 2 (1)
    # 1 -> 2 (1)
    # 2 -> 3 (3)
    # 3 -> 1 (1)
    # Node 4 is isolated.

    src = [0, 0, 1, 2, 3]
    dst = [1, 2, 2, 3, 1]
    weights = [2, 1, 1, 3, 1]

    return gr_build_graph(
        src,
        dst,
        weights,
        directed=True,
        n=5,
    )


def test_graph_creation(sample_graph):
    assert sample_graph.n == 5
    assert sample_graph.n_edges == 5
    assert sample_graph.directed is True


def test_graph_neighbors(sample_graph):
    out_degree = np.diff(sample_graph.out_indptr)

    assert out_degree.tolist() == [2, 1, 1, 1, 0]


def test_bfs_sequential(sample_graph):
    result = gr_run_sequential(
        sample_graph,
        "bfs",
        params={"source": 0},
    )

    assert result["status"] == "completed"

    stats = result["result"]

    assert stats["distances"] == [0, 1, 1, 2, -1]
    assert stats["reached"] == 4
    assert stats["max_depth"] == 2


def test_shortest_path_sequential(sample_graph):
    result = gr_run_sequential(
        sample_graph,
        "shortest_path",
        params={"source": 0},
    )

    assert result["status"] == "completed"

    distances = result["result"]["distances"]

    assert distances[:4] == [0.0, 2.0, 1.0, 4.0]
    assert np.isinf(distances[4])


def test_degree_centrality_sequential(sample_graph):
    result = gr_run_sequential(
        sample_graph,
        "degree_centrality",
    )

    assert result["status"] == "completed"

    stats = result["result"]

    assert stats["out_degree"] == [2, 1, 1, 1, 0]
    assert stats["in_degree"] == [0, 2, 2, 1, 0]
    assert stats["max_out_degree"] == 2
    assert stats["max_in_degree"] == 2


def test_pagerank_sequential(sample_graph):
    result = gr_run_sequential(
        sample_graph,
        "pagerank",
        params={
            "max_iter": 200,
            "tol": 1e-8,
        },
    )

    assert result["status"] in ("completed", "max_iterations")

    stats = result["result"]

    assert len(stats["pagerank"]) == 5
    assert np.isclose(stats["rank_sum"], 1.0, atol=1e-6)
    assert all(rank >= 0 for rank in stats["pagerank"])


def test_invalid_algorithm(sample_graph):
    with pytest.raises(ValueError):
        gr_run_sequential(sample_graph, "invalid_algorithm")


def test_invalid_parameters(sample_graph):
    with pytest.raises(ValueError):
        gr_run_sequential(
            sample_graph,
            "pagerank",
            params={"damping": 1.5},
        )


def test_multiprocessing_bfs(sample_graph):
    result = gr_run_multicore(
        sample_graph,
        "bfs",
        n_workers=2,
        chunk_size=1,
        params={"source": 0},
    )

    assert result["status"] == "completed"
    assert result["result"]["distances"] == [0, 1, 1, 2, -1]
    assert result["worker_info"]["total_workers"] == 2
    assert result["worker_info"]["failed_tasks"] == 0


def test_multiprocessing_degree(sample_graph):
    result = gr_run_multicore(
        sample_graph,
        "degree_centrality",
        n_workers=2,
        chunk_size=2,
    )

    assert result["status"] == "completed"
    assert result["result"]["out_degree"] == [2, 1, 1, 1, 0]
    assert result["worker_info"]["failed_tasks"] == 0


@pytest.mark.skipif(not DASK_AVAILABLE, reason="Dask is not installed")
def test_dask_bfs(sample_graph):
    result = gr_run_distributed(
        sample_graph,
        "bfs",
        n_workers=2,
        chunk_size=1,
        params={"source": 0},
    )

    assert result["status"] == "completed"
    assert result["result"]["distances"] == [0, 1, 1, 2, -1]
    assert result["worker_info"]["failed_tasks"] == 0
