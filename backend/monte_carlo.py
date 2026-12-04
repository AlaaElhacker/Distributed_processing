import os
import math
import time
import threading

from multiprocessing import Pool

import numpy as np
import psutil

try:
    from dask.distributed import Client, LocalCluster
    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False



mc_DEFAULT_CHUNK = 100_000

mc_DEFAULT_PARAMS = {
    "initial_value": 100_000.0,
    "weights": [0.4, 0.3, 0.2, 0.1],
    "mu": [0.08, 0.06, 0.10, 0.04],
    "sigma": [0.20, 0.15, 0.30, 0.10],
    "correlation": [[1.0, 0.5, 0.3, 0.1],
                    [0.5, 1.0, 0.2, 0.1],
                    [0.3, 0.2, 1.0, 0.0],
                    [0.1, 0.1, 0.0, 1.0]],
    "horizon_years": 1.0,
    "confidence_level": 0.95,
    "n_worst": 10,
    "worst_fraction": 0.01,
}



def mc_validate_params(params):
    params = dict(params)
    required = ['initial_value', 'weights', 'mu', 'sigma', 'correlation', 'horizon_years', 'confidence_level', 'n_worst', 'worst_fraction']
    for key in required:
        if key not in params:
            raise ValueError(f'Missing parameter: {key}')
    weights = np.asarray(params['weights'], dtype=float)
    mu = np.asarray(params['mu'], dtype=float)
    sigma = np.asarray(params['sigma'], dtype=float)
    correlation = np.asarray(params['correlation'], dtype=float)
    n_assets = len(weights)
    if n_assets < 3:
        raise ValueError('Portfolio must contain at least 3 assets.')
    if mu.shape != (n_assets,) or sigma.shape != (n_assets,):
        raise ValueError('Weights, mu and sigma must have the same length.')
    if correlation.shape != (n_assets, n_assets):
        raise ValueError('Invalid correlation matrix shape.')
    if not all((np.all(np.isfinite(x)) for x in [weights, mu, sigma, correlation])):
        raise ValueError('Model parameters must be finite.')
    if np.any(weights < 0):
        raise ValueError('Weights cannot be negative.')
    if not np.isclose(weights.sum(), 1.0, atol=1e-08):
        raise ValueError('Weights must sum to 1.')
    if np.any(sigma < 0):
        raise ValueError('Sigma cannot be negative.')
    if not np.allclose(correlation, correlation.T, atol=1e-10):
        raise ValueError('Correlation matrix must be symmetric.')
    if not np.allclose(np.diag(correlation), 1.0, atol=1e-10):
        raise ValueError('Correlation diagonal must contain ones.')
    if np.any(np.abs(correlation) > 1.0 + 1e-10):
        raise ValueError('Correlation values must be between -1 and 1.')
    try:
        np.linalg.cholesky(correlation)
    except np.linalg.LinAlgError:
        raise ValueError('Correlation matrix must be positive definite.')
    if not np.isfinite(params['initial_value']) or params['initial_value'] <= 0:
        raise ValueError('Initial value must be positive and finite.')
    if not np.isfinite(params['horizon_years']) or params['horizon_years'] <= 0:
        raise ValueError('Investment horizon must be positive and finite.')
    if not 0 < params['confidence_level'] < 1:
        raise ValueError('Confidence level must be between 0 and 1.')
    if not 0 < params['worst_fraction'] <= 1:
        raise ValueError('Worst fraction must be between 0 and 1.')
    if not isinstance(params['n_worst'], (int, np.integer)) or params['n_worst'] < 1:
        raise ValueError('n_worst must be a positive integer.')
    params['weights'] = weights.tolist()
    params['mu'] = mu.tolist()
    params['sigma'] = sigma.tolist()
    params['correlation'] = correlation.tolist()
    return params

def mc_full_params(overrides=None):
    params = {
        key: list(value) if isinstance(value, list) else value
        for key, value in mc_DEFAULT_PARAMS.items()
    }

    params["correlation"] = [
        row.copy() for row in mc_DEFAULT_PARAMS["correlation"]
    ]

    if overrides:
        params.update(overrides)

    return mc_validate_params(params)

def mc_expected_return(params):
    w = np.asarray(params['weights'])
    mu = np.asarray(params['mu'])
    return float((w * np.exp(mu * params['horizon_years'])).sum() - 1)

def mc_simulate_returns(n, seed_state, params):
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError('Number of simulations must be a positive integer.')
    rng = np.random.default_rng(seed_state)
    w = np.asarray(params['weights'])
    mu = np.asarray(params['mu'])
    sigma = np.asarray(params['sigma'])
    T = params['horizon_years']
    chol = np.linalg.cholesky(np.asarray(params['correlation']))
    shocks = rng.standard_normal((n, len(w))) @ chol.T
    growth = np.exp((mu - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * shocks)
    returns = growth @ w - 1.0
    if not np.all(np.isfinite(returns)):
        raise FloatingPointError('Simulation generated non-finite returns.')
    return returns

def mc_make_tasks(n_simulations, chunk_size, seed):
    if not isinstance(n_simulations, (int, np.integer)) or n_simulations <= 0:
        raise ValueError('n_simulations must be a positive integer.')
    if not isinstance(chunk_size, (int, np.integer)) or chunk_size <= 0:
        raise ValueError('chunk_size must be a positive integer.')
    if not isinstance(seed, (int, np.integer)):
        raise ValueError('seed must be an integer.')
    n_chunks = math.ceil(n_simulations / chunk_size)
    seeds = np.random.SeedSequence(int(seed)).spawn(n_chunks)
    sizes = [min(chunk_size, n_simulations - i * chunk_size) for i in range(n_chunks)]
    tasks = list(zip(sizes, seeds))
    if sum((size for size, _ in tasks)) != n_simulations:
        raise RuntimeError('Task generation lost or duplicated simulations.')
    return tasks

def mc_warm_up(_):
    time.sleep(0.3)
    return 0


def mc_keep_successful(outputs, n_expected):
    good = [o for o in outputs if o is not None]
    return (good, n_expected - len(good))

def mc_parallel_overhead(wall_time, good, n_workers):
    compute_time = sum((o[1] for o in good)) / n_workers
    return max(wall_time - compute_time, 0.0)

def mc_worker_times(good):
    per_worker = {}
    for _, task_time, pid in good:
        per_worker[str(pid)] = per_worker.get(str(pid), 0.0) + task_time
    if not per_worker:
        return ({}, 1.0)
    average = sum(per_worker.values()) / len(per_worker)
    return (per_worker, max(per_worker.values()) / average)

def mc_current_memory_mb():
    me = psutil.Process()
    total = 0
    for p in [me] + me.children(recursive=True):
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total / 1024 ** 2

def mc_start_monitor():
    monitor = {'cpu': [], 'memory': [], 'running': True}

    def sample():
        psutil.cpu_percent(None)
        while monitor['running']:
            time.sleep(0.1)
            monitor['cpu'].append(psutil.cpu_percent(None))
            monitor['memory'].append(mc_current_memory_mb())
    monitor['thread'] = threading.Thread(target=sample, daemon=True)
    monitor['thread'].start()
    return monitor

def mc_stop_monitor(monitor):
    monitor['memory'].append(mc_current_memory_mb())
    monitor['running'] = False
    monitor['thread'].join()
    avg_cpu = sum(monitor['cpu']) / len(monitor['cpu']) if monitor['cpu'] else 0.0
    return (avg_cpu, max(monitor['memory']))

def mc_process_chunk(n, seed_state, params):
    # Return every simulated portfolio return so global percentiles are exact.
    return mc_simulate_returns(n, seed_state, params)


def mc_run_task(n, seed_state, params):
    started = time.perf_counter()
    returns = mc_process_chunk(n, seed_state, params)
    return returns, time.perf_counter() - started, os.getpid()

def mc_run_task_packed(args):
    return mc_run_task(*args)

def mc_merge_stats(return_arrays, params):
    if not return_arrays:
        raise ValueError("No simulation results were returned.")

    returns = np.concatenate(return_arrays)
    total = len(returns)
    if total == 0:
        raise ValueError("No simulations were completed.")

    mean_return = float(np.mean(returns))
    std_return = float(np.std(returns))
    confidence = params["confidence_level"]
    var_quantile = float(np.quantile(returns, 1.0 - confidence))

    tail_count = max(1, math.ceil(params["worst_fraction"] * total))
    worst_tail = np.partition(returns, tail_count - 1)[:tail_count]
    worst_values = np.partition(returns, min(params["n_worst"], total) - 1)[:min(params["n_worst"], total)]

    initial_value = params["initial_value"]
    return {
        "n_simulations": int(total),
        "mean_return": mean_return,
        "std_return": std_return,
        "std_error": float(std_return / math.sqrt(total)),
        "probability_of_loss": float(np.mean(returns < 0)),
        "confidence_level": confidence,
        "var_return": float(-var_quantile),
        "var_amount": float(-var_quantile * initial_value),
        "worst_case_return": float(np.min(returns)),
        "worst_case_value": float(initial_value * (1.0 + np.min(returns))),
        "worst_outcomes": (initial_value * (1.0 + np.sort(worst_values))).tolist(),
        "best_case_return": float(np.max(returns)),
        "worst_fraction_return": float(np.mean(worst_tail)),
        "worst_fraction_value": float(initial_value * (1.0 + np.mean(worst_tail))),
         # Backward compatibility
        "worst_1pct_return": float(np.mean(worst_tail)),
        "worst_1pct_value": float(initial_value * (1.0 + np.mean(worst_tail))),
    }


def mc_make_summary(mode, params, stats, elapsed, startup, cpu, memory,
                    n_workers, baseline_time=None, task_times=None, worker_times=None):
    speedup = None
    efficiency = None
    if baseline_time is not None and elapsed > 0 and mode != "sequential":
        speedup = baseline_time / elapsed
        efficiency = speedup / n_workers

    return {
        "algorithm": "monte_carlo",
        "execution_mode": mode,
        "parameters": params,
        "metrics": {
            "execution_time": float(elapsed),
            "startup_time": float(startup),
            "memory_usage_mb": float(memory),
            "cpu_usage_percent": float(cpu),
            "speedup": speedup,
            "efficiency": efficiency,
        },
        "result": stats,
        "worker_info": {
            "total_workers": int(n_workers),
            "completed_tasks": len(task_times or []),
            "failed_tasks": 0,
        },
        "task_times": task_times or [],
        "worker_times": worker_times or {},
        "status": "completed",
    }


def mc_run_sequential(n_simulations, chunk_size=mc_DEFAULT_CHUNK, seed=42, params=None):
    model = mc_full_params(params)
    tasks = mc_make_tasks(n_simulations, chunk_size, seed)
    monitor = mc_start_monitor()
    started = time.perf_counter()

    outputs = []
    task_times = []
    for n, seed_state in tasks:
        returns, duration, pid = mc_run_task(n, seed_state, model)
        outputs.append(returns)
        task_times.append(duration)

    elapsed = time.perf_counter() - started
    cpu, memory = mc_stop_monitor(monitor)
    stats = mc_merge_stats(outputs, model)
    return mc_make_summary("sequential", model, stats, elapsed, 0.0, cpu, memory,
                           1, task_times=task_times, worker_times={str(os.getpid()): sum(task_times)})


def mc_run_multicore(n_simulations, n_workers=4, chunk_size=mc_DEFAULT_CHUNK,
                     seed=42, params=None, baseline_time=None):
    if not isinstance(n_workers, (int, np.integer)) or n_workers < 1:
        raise ValueError("n_workers must be a positive integer.")                 
    model = mc_full_params(params)
    tasks = mc_make_tasks(n_simulations, chunk_size, seed)
    args = [(n, seed_state, model) for n, seed_state in tasks]

    startup_started = time.perf_counter()
    pool = Pool(processes=n_workers)
    pool.map(mc_warm_up, range(n_workers))
    startup = time.perf_counter() - startup_started

    monitor = mc_start_monitor()
    started = time.perf_counter()
    try:
        outputs = pool.starmap(mc_run_task, args)
    finally:
        elapsed = time.perf_counter() - started
        cpu, memory = mc_stop_monitor(monitor)
        pool.close()
        pool.join()

    return_arrays = [item[0] for item in outputs]
    task_times = [item[1] for item in outputs]
    per_worker = {}
    for _, duration, pid in outputs:
        per_worker[str(pid)] = per_worker.get(str(pid), 0.0) + duration

    stats = mc_merge_stats(return_arrays, model)
    return mc_make_summary("multiprocessing", model, stats, elapsed, startup,
                           cpu, memory, n_workers, baseline_time, task_times, per_worker)


def mc_run_distributed(n_simulations, n_workers=4, chunk_size=mc_DEFAULT_CHUNK,
                       seed=42, params=None, baseline_time=None):

    if not DASK_AVAILABLE:
        raise ImportError(
            'Install Dask with: pip install "dask[distributed]"'
        )

    if not isinstance(n_workers, (int, np.integer)) or n_workers < 1:
        raise ValueError("n_workers must be a positive integer.")

    model = mc_full_params(params)
    tasks = mc_make_tasks(n_simulations, chunk_size, seed)

    from backend.common import active_dask_client

    startup_started = time.perf_counter()
    cluster = LocalCluster(n_workers=n_workers, threads_per_worker=1,
                           processes=True, dashboard_address=None)
    client = Client(cluster)
    startup = time.perf_counter() - startup_started

    try:
        with active_dask_client(client, allow_kill=(n_workers >= 2)):
            monitor = mc_start_monitor()
            try:
                started = time.perf_counter()
                futures = [client.submit(mc_run_task, n, seed_state, model, pure=False, retries=2)
                           for n, seed_state in tasks]
                outputs = client.gather(futures)
                elapsed = time.perf_counter() - started
                cpu, memory = mc_stop_monitor(monitor)
                monitor = None
            finally:
                if monitor is not None:
                    mc_stop_monitor(monitor)

            return_arrays = [item[0] for item in outputs]
            task_times = [item[1] for item in outputs]
            per_worker = {}
            for _, duration, pid in outputs:
                per_worker[str(pid)] = per_worker.get(str(pid), 0.0) + duration

            stats = mc_merge_stats(return_arrays, model)
            return mc_make_summary("dask", model, stats, elapsed, startup,
                                   cpu, memory, n_workers, baseline_time, task_times, per_worker)
    finally:
        client.close()
        cluster.close()

