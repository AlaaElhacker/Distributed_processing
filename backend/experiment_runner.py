"""Experiment runner: the single entry point the GUI/services call.

    frames = run_experiment(config, tracker)

returns {"runs": DataFrame, "summary": DataFrame}.
The runner never touches Qt. Progress is reported through a ProgressTracker and
Stop is handled cooperatively (tracker.check_cancel() between runs).
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from backend.common import (ExperimentConfig, ProgressTracker, ExperimentCancelled,
                            PRESETS, PARALLEL_MODES, DASK_AVAILABLE, size_key, size_label)
from backend.kmeans import (km_generate_dataset, km_load_dataset, km_validate_dataset,
                            km_pick_initial_centers, km_combine_partials, km_has_converged,
                            km_final_metrics, km_run_sequential, km_run_multicore,
                            km_run_distributed)
from backend.graph import (gr_generate_graph, gr_load_graph, gr_pick_sources,
                           gr_run_sequential, gr_run_multicore, gr_run_distributed)
from backend.monte_carlo import (mc_full_params, mc_merge_stats,
                                 mc_run_sequential, mc_run_multicore, mc_run_distributed)
from backend.scheduler import make_scheduler, _package, _require_all

# =====================================================================
# 1. Data loading / generation (one cached dataset at a time to save RAM)
# =====================================================================
_cache = {}


def get_data(cfg: ExperimentConfig, size):
    key = (cfg.problem, size, cfg.seed, cfg.data_path, cfg.k)
    if key not in _cache:
        _cache.clear()
        if cfg.problem == "kmeans":
            _cache[key] = (km_load_dataset(cfg.data_path) if cfg.data_path
                           else km_generate_dataset(size, 2, cfg.k, cfg.seed))
        elif cfg.problem == "graph":
            _cache[key] = (gr_load_graph(cfg.data_path) if cfg.data_path
                           else gr_generate_graph(size[0], size[1], False, cfg.seed))
        else:
            _cache[key] = None          # Monte Carlo generates its scenarios inside the tasks
    return _cache[key]


# =====================================================================
# 2. One run -> one row with the SAME column names for all problems
# =====================================================================
def run_once(cfg: ExperimentConfig, mode, size, workers, chunk):
    d = get_data(cfg, size)
    if cfg.problem == "kmeans":
        r = (km_run_sequential(d, cfg.k, max_iter=cfg.max_iter, seed=cfg.seed) if mode == "Sequential" else
             km_run_multicore(d, cfg.k, workers, chunk, cfg.max_iter, seed=cfg.seed) if mode == "Multi-core" else
             km_run_distributed(d, cfg.k, workers, chunk, cfg.max_iter, seed=cfg.seed))
        m, res = r["metrics"], r["result"]
        return dict(time_s=m["execution_time"], startup_s=res["startup_time"],
                    overhead_s=m["parallel_overhead_estimate_seconds"], mem_mb=m["memory_usage_mb"],
                    cpu_pct=m["cpu_usage_percent"], tasks=r["worker_info"]["completed_tasks"],
                    failed=r["worker_info"]["failed_tasks"], iterations=res["iterations"],
                    quality=res["inertia"], result=res)

    if cfg.problem == "monte_carlo":
        r = (mc_run_sequential(size, chunk, cfg.seed) if mode == "Sequential" else
             mc_run_multicore(size, workers, chunk, cfg.seed) if mode == "Multi-core" else
             mc_run_distributed(size, workers, chunk, cfg.seed))
        m = r["metrics"]
        ov = 0.0 if mode == "Sequential" else max(m["execution_time"] - sum(r["task_times"]) / workers, 0.0)
        return dict(time_s=m["execution_time"], startup_s=m["startup_time"], overhead_s=ov,
                    mem_mb=m["memory_usage_mb"], cpu_pct=m["cpu_usage_percent"],
                    tasks=r["worker_info"]["completed_tasks"], failed=r["worker_info"]["failed_tasks"],
                    iterations=np.nan, quality=r["result"]["var_return"], result=r["result"])

    a = cfg.graph_algorithm
    r = (gr_run_sequential(d, a) if mode == "Sequential" else
         gr_run_multicore(d, a, workers, chunk) if mode == "Multi-core" else
         gr_run_distributed(d, a, workers, chunk))
    m, res, w = r["metrics"], r["result"], r["worker_info"]
    return dict(time_s=m["execution_time"], startup_s=m["startup_time"],
                overhead_s=m["parallel_residual_seconds"], mem_mb=m["memory_usage_mb"],
                cpu_pct=m["cpu_usage_machine_percent"], tasks=w["completed_tasks"],
                failed=w["failed_tasks"], iterations=res["iterations"],
                quality=res.get("rank_sum", np.nan), result=res)


# =====================================================================
# 3. Grids of runs (with repetitions, cancel and error capture)
# =====================================================================
def _results_match(problem: str, graph_algorithm: str, dist_res: dict, seq_res: dict) -> tuple[bool, str]:
    if problem == "kmeans":
        c_ok = bool(np.allclose(dist_res["centers"], seq_res["centers"], rtol=1e-5, atol=1e-6))
        i_ok = bool(np.isclose(dist_res["inertia"], seq_res["inertia"], rtol=1e-5, atol=1e-6))
        ok = c_ok and i_ok
        return ok, f"K-Means centers match={c_ok}, inertia={dist_res['inertia']:.4g} vs seq={seq_res['inertia']:.4g}"
    if problem == "monte_carlo":
        m_ok = bool(np.isclose(dist_res["mean_return"], seq_res["mean_return"], rtol=1e-9, atol=1e-12))
        v_ok = bool(np.isclose(dist_res["var_return"], seq_res["var_return"], rtol=1e-9, atol=1e-12))
        w_ok = bool(np.isclose(dist_res["worst_case_return"], seq_res["worst_case_return"], rtol=1e-9, atol=1e-12))
        ok = m_ok and v_ok and w_ok
        return ok, f"Monte Carlo mean/VaR/worst match Sequential={ok} (VaR={dist_res['var_return']:.6f})"
    if graph_algorithm in ("bfs", "shortest_path"):
        ok = bool(np.allclose(dist_res["distances"], seq_res["distances"], equal_nan=True))
        return ok, f"Graph {graph_algorithm} distances match Sequential={ok}"
    if graph_algorithm == "pagerank":
        ok = bool(np.allclose(dist_res["pagerank"], seq_res["pagerank"], atol=1e-6))
        return ok, f"Graph PageRank ranks match Sequential (atol=1e-6)={ok}"
    ok = (
        dist_res["out_degree"] == seq_res["out_degree"]
        and dist_res["in_degree"] == seq_res["in_degree"]
    )
    return ok, f"Graph degree centrality matches Sequential={ok}"


def run_grid(cfg, experiment, configs, tracker: ProgressTracker, keep_results=False):
    """configs = [(mode, size, workers, chunk), ...]. Each is repeated cfg.repetitions times."""
    rows = []
    seq_refs = {}
    for mode, size, workers, chunk in configs:
        for rep in range(1, cfg.repetitions + 1):
            tracker.check_cancel()
            tracker.set_current(mode, 1 if mode == "Sequential" else workers,
                                f"{experiment} | size={size_label(size)} chunk={chunk} rep={rep}")
            row = dict(experiment=experiment, mode=mode, size=size_key(size),
                       size_label=size_label(size), workers=workers, chunk=chunk, rep=rep)
            try:
                out = run_once(cfg, mode, size, workers, chunk)
                result = out.pop("result")
                row.update(out, status="ok")
                if keep_results:
                    row["_result"] = result
                tracker.task_done(int(out["tasks"]), int(out["failed"]))
                tracker.record_run_time(out["time_s"], f"{mode} • {out['tasks']} tasks")
                tracker.log(
                    f"{mode} ({experiment}, size={size_label(size)}, chunk={chunk}) finished in "
                    f"{out['time_s']:.3f}s — {out['tasks']} task(s)"
                )
                sk = size_key(size)
                if mode == "Sequential":
                    seq_refs[sk] = result
                elif mode == "Distributed" and tracker.consume_fault_pending():
                    ref = seq_refs.get(sk)
                    if ref is None:
                        ref = run_once(cfg, "Sequential", size, 1, chunk)["result"]
                        seq_refs[sk] = ref
                    ok, msg = _results_match(cfg.problem, cfg.graph_algorithm, result, ref)
                    tracker.mark_fault_verified(ok, msg)
                    tracker.log(f"RECOVERY VERIFIED: {msg}" if ok else f"RECOVERY MISMATCH: {msg}")
                    if not ok:
                        raise RuntimeError(f"Post-recovery verification failed: {msg}")
            except ExperimentCancelled:
                raise
            except Exception as e:                       # one bad run must not kill the batch
                row.update(status=f"failed: {type(e).__name__}: {e}")
                tracker.task_done(0, 1)
                tracker.log(f"{mode} run failed: {e}")
            tracker.run_finished()
            rows.append(row)
    return pd.DataFrame(rows)


def add_speedup(df):
    """Speedup = mean sequential time (same experiment+size) / run time; Efficiency = S / workers."""
    base = (df[(df["mode"] == "Sequential") & (df["status"] == "ok")]
            .groupby(["experiment", "size"])["time_s"].mean().rename("seq_time"))
    df = df.join(base, on=["experiment", "size"])
    df["speedup"] = df["seq_time"] / df["time_s"]
    df["efficiency"] = df["speedup"] / df["workers"]
    return df


def summarize(runs):
    ok = runs[runs["status"] == "ok"]
    if ok.empty:
        reason = runs["status"].iloc[0] if len(runs) else "no runs"
        raise RuntimeError(f"All runs failed. First reason: {reason}")
    s = ok.groupby(["experiment", "mode", "size", "size_label", "workers", "chunk"], as_index=False).agg(
        time_mean=("time_s", "mean"), time_std=("time_s", "std"), startup_s=("startup_s", "mean"),
        overhead_s=("overhead_s", "mean"), mem_mb=("mem_mb", "max"), cpu_pct=("cpu_pct", "mean"),
        speedup=("speedup", "mean"), efficiency=("efficiency", "mean"),
        quality=("quality", "mean"), iterations=("iterations", "mean"),
        tasks=("tasks", "mean"), runs=("rep", "count"))
    s["overhead_pct"] = 100 * s["overhead_s"] / s["time_mean"]
    return s


# =====================================================================
# 4. Build the list of configs for each experiment kind
# =====================================================================
def _par_modes(cfg):
    return [m for m in cfg.modes if m in PARALLEL_MODES]


def build_grids(cfg: ExperimentConfig):
    preset = PRESETS[cfg.problem]
    par = _par_modes(cfg)
    grids = {}

    if "modes" in cfg.experiments:
        g = []
        # "all_sizes" in cfg.experiments -> compare modes on every required dataset size
        sizes = [cfg.size] if (cfg.data_path or "all_sizes" not in cfg.experiments) else preset["sizes"]
        for s in sizes:
            g.append(("Sequential", s, 1, cfg.chunk_size))
            g += [(m, s, cfg.workers, cfg.chunk_size) for m in par]
        grids["modes"] = g

    if "workers" in cfg.experiments:
        g = [("Sequential", cfg.size, 1, cfg.chunk_size)]
        g += [(m, cfg.size, w, cfg.chunk_size) for w in cfg.worker_list for m in par]
        grids["workers"] = g

    if "chunks" in cfg.experiments:
        chunks = cfg.chunk_list or preset["chunks"]
        g = [("Sequential", cfg.size, 1, cfg.chunk_size)]
        g += [(m, cfg.size, cfg.workers, c) for c in chunks for m in par]
        grids["chunks"] = g
    return grids


def run_experiment(cfg: ExperimentConfig, tracker: ProgressTracker):
    """Runs everything the user selected. Returns {"runs": df, "summary": df, "config": dict}."""
    cfg.validate()
    grids = build_grids(cfg)
    tracker.begin(sum(len(g) for g in grids.values()) * cfg.repetitions)
    try:
        frames = [run_grid(cfg, name, g, tracker) for name, g in grids.items()]
        runs = add_speedup(pd.concat(frames, ignore_index=True))
        summary = summarize(runs)
        tracker.finish("finished")
        return {"runs": runs, "summary": summary, "config": cfg.to_dict()}
    except ExperimentCancelled:
        tracker.finish("cancelled")
        raise
    except Exception as e:
        tracker.finish("error", f"{type(e).__name__}: {e}")
        raise


# =====================================================================
# 5. Scheduled runs (static / dynamic / LPT) -> feed the worker timeline
# =====================================================================
def skewed_sizes(total, base_size, skew=0.0, seed=0):
    """Split `total` items into ~total/base_size chunks. skew>0 -> unequal chunks (imbalance)."""
    n_chunks = max(1, math.ceil(total / base_size))
    if skew <= 0:
        sizes = np.full(n_chunks, base_size, dtype=np.int64)
        sizes[-1] = total - base_size * (n_chunks - 1)
        return sizes.tolist()
    rng = np.random.default_rng(seed)
    w = rng.lognormal(0.0, skew, n_chunks)
    sizes = np.maximum(1, np.floor(w / w.sum() * total)).astype(np.int64)
    sizes[np.argmax(sizes)] += total - sizes.sum()
    assert sizes.sum() == total and sizes.min() >= 1
    return sizes.tolist()


def _ranges(sizes):
    edges = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def run_kmeans_scheduled(data, k, backend="multicore", strategy="dynamic", balance=False,
                         n_workers=4, chunk_size=10000, skew=0.0, max_iter=100, tol=1e-4,
                         seed=42, retries=1, fail_ids=(), client=None):
    data = km_validate_dataset(data, k)
    chunks = [data[a:b] for a, b in _ranges(skewed_sizes(len(data), chunk_size, skew, seed))]
    assert sum(len(c) for c in chunks) == len(data)
    centers = km_pick_initial_centers(data, k, seed)
    variance = float(data.var(axis=0).mean())
    iterations, converged = 0, False
    extra = {"client": client} if client is not None else {}
    with make_scheduler(backend, n_workers=n_workers, strategy=strategy, balance=balance,
                        shared={"chunks": chunks}, retries=retries, fail_ids=fail_ids, **extra) as s:
        for it in range(1, max_iter + 1):
            tasks = [{"task_id": f"KM-{it}-{i}", "algorithm": "kmeans", "args": (i, centers),
                      "cost": len(c)} for i, c in enumerate(chunks)]
            parts = s.run_batch(tasks)
            _require_all(parts, tasks)
            new_centers, _, _ = km_combine_partials([(p[0], p[1], p[2], 0.0) for p in parts], centers)
            converged = km_has_converged(centers, new_centers, tol, variance)
            centers, iterations = new_centers, it
            if converged:
                break
        tasks = [{"task_id": f"KM-final-{i}", "algorithm": "kmeans", "args": (i, centers),
                  "cost": len(c)} for i, c in enumerate(chunks)]
        parts = s.run_batch(tasks)
        _require_all(parts, tasks)
        inertia, counts = km_final_metrics([(p[0], p[1], p[2], 0.0) for p in parts], centers)
    return _package(s, {"centers": centers, "inertia": inertia, "iterations": iterations,
                        "converged": converged, "cluster_sizes": counts})


def run_monte_carlo_scheduled(n_simulations, backend="multicore", strategy="dynamic", balance=False,
                              n_workers=4, chunk_size=100_000, skew=0.0, seed=42, params=None,
                              retries=1, fail_ids=(), client=None):
    model = mc_full_params(params)
    sizes = skewed_sizes(n_simulations, chunk_size, skew, seed)
    seeds = np.random.SeedSequence(int(seed)).spawn(len(sizes))
    tasks = [{"task_id": f"MC-{i}", "algorithm": "monte_carlo", "args": (int(n), ss, model),
              "cost": int(n)} for i, (n, ss) in enumerate(zip(sizes, seeds))]
    extra = {"client": client} if client is not None else {}
    with make_scheduler(backend, n_workers=n_workers, strategy=strategy, balance=balance,
                        retries=retries, fail_ids=fail_ids, **extra) as s:
        parts = s.run_batch(tasks)
        _require_all(parts, tasks)
    return _package(s, mc_merge_stats(parts, model))


def run_graph_scheduled(graph, algorithm="degree", backend="multicore", strategy="dynamic",
                        balance=False, n_workers=4, chunk_size=10000, skew=0.0,
                        n_sources=64, sources_per_task=4, damping=0.85, tol=1e-8, max_iter=100,
                        seed=42, retries=1, fail_ids=(), client=None):
    algorithm = {"degree_centrality": "degree"}.get(algorithm, algorithm)
    if algorithm not in ("degree", "bfs", "shortest_path", "pagerank"):
        raise ValueError("algorithm must be degree, bfs, shortest_path or pagerank")
    g = graph
    kw = dict(n_workers=n_workers, strategy=strategy, balance=balance, shared={"graph": g},
              retries=retries, fail_ids=fail_ids)
    if client is not None:
        kw["client"] = client
    node_ranges = _ranges(skewed_sizes(g.n, chunk_size, skew, seed))

    if algorithm == "degree":
        tasks = [{"task_id": f"GR-DEGREE-{i}", "algorithm": "graph_degree", "args": (a, b),
                  "cost": int(g.out_indptr[b] - g.out_indptr[a]) + (b - a)}
                 for i, (a, b) in enumerate(node_ranges)]
        with make_scheduler(backend, **kw) as s:
            parts = s.run_batch(tasks)
            _require_all(parts, tasks)
        ordered = sorted(parts, key=lambda p: p[0])
        return _package(s, {"out_degree": np.concatenate([p[1] for p in ordered]),
                            "in_degree": np.concatenate([p[2] for p in ordered])})

    if algorithm in ("bfs", "shortest_path"):
        sources = gr_pick_sources(g, {"n_sources": n_sources, "seed": seed})
        groups = [sources[a:b] for a, b in _ranges(skewed_sizes(len(sources), sources_per_task, skew, seed))]
        name = "graph_bfs" if algorithm == "bfs" else "graph_shortest_path"
        tasks = [{"task_id": f"GR-{algorithm.upper()}-{i}", "algorithm": name, "args": grp,
                  "cost": len(grp)} for i, grp in enumerate(groups)]
        with make_scheduler(backend, **kw) as s:
            parts = s.run_batch(tasks)
            _require_all(parts, tasks)
        return _package(s, {"sources": sources, "per_source": [x for p in parts for x in p]})

    n = g.n
    out_degree = np.diff(g.out_indptr).astype(np.float64)
    has_out, dangling = out_degree > 0, out_degree == 0
    ranks = np.full(n, 1.0 / n)
    iterations, converged = 0, False
    with make_scheduler(backend, **kw) as s:
        for it in range(1, max_iter + 1):
            contribution = np.zeros(n)
            contribution[has_out] = ranks[has_out] / out_degree[has_out]
            tasks = [{"task_id": f"PR-{it}-{i}", "algorithm": "graph_pagerank", "args": (a, b),
                      "cost": int(g.in_indptr[b] - g.in_indptr[a]) + (b - a)}
                     for i, (a, b) in enumerate(node_ranges)]
            parts = s.run_batch(tasks, batch_data=contribution)
            _require_all(parts, tasks)
            incoming = np.zeros(n)
            for start, values in parts:
                incoming[start:start + len(values)] = values
            new_ranks = (1 - damping) / n + damping * ranks[dangling].sum() / n + damping * incoming
            diff = float(np.abs(new_ranks - ranks).sum())
            ranks, iterations = new_ranks, it
            if diff < tol:
                converged = True
                break
    return _package(s, {"ranks": ranks, "iterations": iterations, "converged": converged})


def run_scheduled(cfg: ExperimentConfig, backend="multicore", strategy=None, balance=None,
                  skew=1.0, max_iter=10, fail_ids=(), client=None):
    """One scheduled run for whatever problem is in cfg. Returns the _package dict
    {"result", "timeline", "per_worker", "summary"} used by the worker-timeline chart."""
    strategy = strategy or cfg.strategy
    balance = cfg.balance if balance is None else balance
    d = get_data(cfg, cfg.size)
    kw = dict(backend=backend, strategy=strategy, balance=balance, n_workers=cfg.workers,
              chunk_size=cfg.chunk_size, skew=skew, seed=cfg.seed, fail_ids=fail_ids, client=client)
    if cfg.problem == "kmeans":
        return run_kmeans_scheduled(d, cfg.k, max_iter=max_iter, **kw)
    if cfg.problem == "monte_carlo":
        return run_monte_carlo_scheduled(cfg.size, **kw)
    return run_graph_scheduled(d, cfg.graph_algorithm, max_iter=max_iter, **kw)


def run_timeline_comparison(cfg: ExperimentConfig, tracker: ProgressTracker, backend="multicore"):
    """Chart 4 data: static (before balancing) / static+LPT (after) / dynamic, on the same workload."""
    scenarios = {"Static (before)": ("static", False),
                 "Static + LPT (after)": ("static", True),
                 "Dynamic": ("dynamic", False)}
    tracker.begin(len(scenarios))
    out = {}
    try:
        for name, (strategy, balance) in scenarios.items():
            tracker.check_cancel()
            tracker.set_current(f"{backend}", cfg.workers, name)
            out[name] = run_scheduled(cfg, backend, strategy, balance)
            s = out[name]["summary"]
            tracker.task_done(int(s["completed"]), int(s["failed_attempts"]))
            tracker.record_run_time(s["makespan_s"], f"{name} • {s['completed']} tasks")
            tracker.log(
                f"Timeline [{name}] ({backend}) finished in {s['makespan_s']:.3f}s — "
                f"{s['completed']} task(s), imbalance={s['imbalance_ratio']:.2f}"
            )
            tracker.run_finished()
        tracker.finish("finished")
        return out
    except ExperimentCancelled:
        tracker.finish("cancelled")
        raise
    except Exception as e:
        tracker.finish("error", f"{type(e).__name__}: {e}")
        raise