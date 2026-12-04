import os
import csv
import math
import time
import threading
import statistics
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from multiprocessing import Pool, RawArray
import multiprocessing as mp

import numpy as np
import pandas as pd
import psutil
import matplotlib.pyplot as plt


def km_validate_dataset(data, k):
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError('Dataset must be a 2D numeric array.')
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError('Dataset must contain at least one point and one feature.')
    if not np.isfinite(data).all():
        raise ValueError('Dataset contains NaN or infinite values.')
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError('k must be a positive integer.')
    if k > len(data):
        raise ValueError('k cannot be greater than the number of data points.')
    return np.ascontiguousarray(data)

def km_validate_run_parameters(n_workers=None, chunk_size=None, max_iter=100, tol=0.0001):
    if n_workers is not None and (not isinstance(n_workers, int) or n_workers < 1):
        raise ValueError('n_workers must be a positive integer.')
    if chunk_size is not None and (not isinstance(chunk_size, int) or chunk_size < 1):
        raise ValueError('chunk_size must be a positive integer.')
    if not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError('max_iter must be a positive integer.')
    if tol < 0:
        raise ValueError('tol cannot be negative.')

def km_generate_dataset(n_points, n_features=2, n_clusters=5, seed=42):
    if n_points < 1 or n_features < 1 or n_clusters < 1:
        raise ValueError('n_points, n_features and n_clusters must be positive.')
    rng = np.random.default_rng(seed)
    blob_centers = rng.uniform(-50, 50, (n_clusters, n_features))
    labels = rng.integers(0, n_clusters, n_points)
    data = blob_centers[labels] + rng.normal(0, 3, (n_points, n_features))
    return np.ascontiguousarray(data, dtype=np.float64)

def km_load_dataset(path, delimiter=',', skip_header=False):
    data = np.loadtxt(path, delimiter=delimiter, skiprows=1 if skip_header else 0)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.ndim != 2 or data.size == 0:
        raise ValueError('Loaded dataset is empty or has an invalid shape.')
    if not np.isfinite(data).all():
        raise ValueError('Dataset contains NaN or infinite values.')
    return np.ascontiguousarray(data, dtype=np.float64)

def km_split_into_chunks(data, chunk_size):
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive.')
    return [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]

def km_pick_initial_centers(data, k, seed=42):
    data = km_validate_dataset(data, k)
    rng = np.random.default_rng(seed)
    centers = [data[rng.integers(len(data))].copy()]
    closest_distances = np.sum((data - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        total = closest_distances.sum()
        if total <= 0 or not np.isfinite(total):
            remaining = [i for i in range(len(data)) if not any((np.array_equal(data[i], center) for center in centers))]
            idx = rng.choice(remaining) if remaining else rng.integers(len(data))
        else:
            idx = rng.choice(len(data), p=closest_distances / total)
        candidate = data[idx].copy()
        centers.append(candidate)
        candidate_distances = np.sum((data - candidate) ** 2, axis=1)
        closest_distances = np.minimum(closest_distances, candidate_distances)
    return np.asarray(centers, dtype=np.float64)

def km_process_chunk(chunk, centers):
    k = len(centers)
    distances = np.sum(chunk * chunk, axis=1)[:, None] - 2.0 * (chunk @ centers.T) + np.sum(centers * centers, axis=1)[None, :]
    np.maximum(distances, 0.0, out=distances)
    labels = np.argmin(distances, axis=1)
    counts = np.bincount(labels, minlength=k).astype(np.int64)
    sums = np.zeros_like(centers, dtype=np.float64)
    for feature in range(chunk.shape[1]):
        sums[:, feature] = np.bincount(labels, weights=chunk[:, feature], minlength=k)
    inertia = float(np.sum(distances[np.arange(len(chunk)), labels]))
    return (sums, counts, inertia)

def km_run_task(chunk, centers):
    started = time.perf_counter()
    sums, counts, inertia = km_process_chunk(chunk, centers)
    duration = time.perf_counter() - started
    return (sums, counts, inertia, duration)

def km_combine_partials(partials, old_centers):
    if not partials:
        raise RuntimeError('No chunk results were returned.')
    total_sums = np.zeros_like(old_centers, dtype=np.float64)
    total_counts = np.zeros(len(old_centers), dtype=np.int64)
    total_inertia = 0.0
    for sums, counts, inertia, _duration in partials:
        total_sums += sums
        total_counts += counts
        total_inertia += inertia
    new_centers = old_centers.copy()
    non_empty = total_counts > 0
    new_centers[non_empty] = total_sums[non_empty] / total_counts[non_empty, None]
    return (new_centers, float(total_inertia), total_counts)

def km_has_converged(old_centers, new_centers, tol, data_variance):
    movement = float(np.sum((new_centers - old_centers) ** 2))
    threshold = tol * float(data_variance)
    return movement <= threshold

def km_final_metrics(partials, centers):
    total_inertia = sum((p[2] for p in partials))
    total_counts = np.sum([p[1] for p in partials], axis=0)
    return (float(total_inertia), total_counts.astype(np.int64))

class km_ResourceMonitor:

    def __init__(self, interval=0.2):
        self.interval = interval
        self.cpu_samples = []
        self.memory_samples = []
        self.running = False
        self.thread = None

    def _sample_memory(self):
        process = psutil.Process()
        total = 0
        try:
            processes = [process] + process.children(recursive=True)
        except psutil.Error:
            processes = [process]
        for proc in processes:
            try:
                total += proc.memory_info().rss
            except psutil.Error:
                pass
        return total / 1024 ** 2

    def _loop(self):
        psutil.cpu_percent(interval=None)
        while self.running:
            time.sleep(self.interval)
            self.cpu_samples.append(psutil.cpu_percent(interval=None))
            self.memory_samples.append(self._sample_memory())

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.memory_samples.append(self._sample_memory())
        self.running = False
        if self.thread is not None:
            self.thread.join()
        avg_cpu = float(np.mean(self.cpu_samples)) if self.cpu_samples else 0.0
        peak_memory = float(max(self.memory_samples)) if self.memory_samples else 0.0
        return (avg_cpu, peak_memory)

def km_make_result(mode, params, centers, inertia, iterations, converged, counts, elapsed, startup, overhead, cpu, memory, n_workers, n_tasks, baseline_time=None):
    speedup = None
    efficiency = None
    if baseline_time is not None and elapsed > 0:
        speedup = baseline_time / elapsed
        efficiency = speedup / n_workers
    return {'algorithm': 'kmeans', 'execution_mode': mode, 'parameters': params, 'metrics': {'execution_time': float(elapsed), 'memory_usage_mb': float(memory), 'cpu_usage_percent': float(cpu), 'speedup': None if speedup is None else float(speedup), 'efficiency': None if efficiency is None else float(efficiency), 'parallel_overhead_estimate_seconds': float(overhead)}, 'result': {'centers': centers.tolist(), 'inertia': float(inertia), 'iterations': int(iterations), 'converged': bool(converged), 'cluster_sizes': counts.astype(int).tolist(), 'startup_time': float(startup)}, 'worker_info': {'workers': int(n_workers), 'completed_tasks': int(n_tasks), 'failed_tasks': 0}, 'status': 'completed'}

def km_estimate_parallel_overhead(wall_time, task_results, n_workers):
    worker_compute_equivalent = sum((item[3] for item in task_results)) / max(n_workers, 1)
    return max(float(wall_time) - worker_compute_equivalent, 0.0)

def km_run_sequential(data, k, max_iter=100, tol=0.0001, seed=42):
    data = km_validate_dataset(data, k)
    km_validate_run_parameters(max_iter=max_iter, tol=tol)
    params = {'n_points': len(data), 'n_features': data.shape[1], 'k': k, 'max_iter': max_iter, 'tol': tol, 'seed': seed}
    monitor = km_ResourceMonitor()
    monitor.start()
    started = time.perf_counter()
    centers = km_pick_initial_centers(data, k, seed)
    data_variance = float(data.var(axis=0).mean())
    inertia = 0.0
    counts = np.zeros(k, dtype=np.int64)
    converged = False
    iterations = 0
    task_count = 0
    try:
        for iteration in range(1, max_iter + 1):
            partial = km_run_task(data, centers)
            task_count += 1
            new_centers, inertia, counts = km_combine_partials([partial], centers)
            iterations = iteration
            converged = km_has_converged(centers, new_centers, tol, data_variance)
            centers = new_centers
            if converged:
                break
        final_partial = km_run_task(data, centers)
        task_count += 1
        inertia, counts = km_final_metrics([final_partial], centers)
    finally:
        elapsed = time.perf_counter() - started
        cpu, memory = monitor.stop()
    return km_make_result('sequential', params, centers, inertia, iterations, converged, counts, elapsed, 0.0, 0.0, cpu, memory, 1, task_count)

def km_run_multicore(data, k, n_workers=4, chunk_size=10000, max_iter=100, tol=0.0001, seed=42, baseline_time=None):
    data = km_validate_dataset(data, k)
    km_validate_run_parameters(n_workers, chunk_size, max_iter, tol)
    chunks = km_split_into_chunks(data, chunk_size)
    params = {'n_points': len(data), 'n_features': data.shape[1], 'k': k, 'n_workers': n_workers, 'chunk_size': chunk_size, 'max_iter': max_iter, 'tol': tol, 'seed': seed}
    startup_started = time.perf_counter()
    pool = Pool(processes=n_workers)
    try:
        pool.map(km__warmup_worker, range(n_workers))
        startup = time.perf_counter() - startup_started
        monitor = km_ResourceMonitor()
        monitor.start()
        started = time.perf_counter()
        centers = km_pick_initial_centers(data, k, seed)
        data_variance = float(data.var(axis=0).mean())
        inertia = 0.0
        counts = np.zeros(k, dtype=np.int64)
        converged = False
        iterations = 0
        task_count = 0
        overhead = 0.0
        try:
            for iteration in range(1, max_iter + 1):
                step_started = time.perf_counter()
                tasks = [(chunk, centers) for chunk in chunks]
                partials = pool.starmap(km_run_task, tasks)
                step_wall = time.perf_counter() - step_started
                task_count += len(partials)
                overhead += km_estimate_parallel_overhead(step_wall, partials, n_workers)
                new_centers, inertia, counts = km_combine_partials(partials, centers)
                iterations = iteration
                converged = km_has_converged(centers, new_centers, tol, data_variance)
                centers = new_centers
                if converged:
                    break
            final_tasks = [(chunk, centers) for chunk in chunks]
            final_partials = pool.starmap(km_run_task, final_tasks)
            task_count += len(final_partials)
            inertia, counts = km_final_metrics(final_partials, centers)
        finally:
            elapsed = time.perf_counter() - started
            cpu, memory = monitor.stop()
        pool.close()
        pool.join()
        return km_make_result('multicore', params, centers, inertia, iterations, converged, counts, elapsed, startup, overhead, cpu, memory, n_workers, task_count, baseline_time)
    except Exception:
        pool.terminate()
        pool.join()
        raise

def km__warmup_worker(_):
    return 1

def km_run_distributed(data, k, n_workers=4, chunk_size=10000, max_iter=100, tol=0.0001, seed=42, baseline_time=None, retries=2):
    from dask.distributed import Client, LocalCluster
    from backend.common import active_dask_client
    data = km_validate_dataset(data, k)
    km_validate_run_parameters(n_workers, chunk_size, max_iter, tol)
    if retries < 0:
        raise ValueError('retries cannot be negative.')
    chunks = km_split_into_chunks(data, chunk_size)
    params = {'n_points': len(data), 'n_features': data.shape[1], 'k': k, 'n_workers': n_workers, 'chunk_size': chunk_size, 'max_iter': max_iter, 'tol': tol, 'seed': seed, 'task_retries': retries}
    startup_started = time.perf_counter()
    cluster = LocalCluster(n_workers=n_workers, threads_per_worker=1, processes=True, dashboard_address=None)
    client = Client(cluster)
    startup = time.perf_counter() - startup_started
    try:
        monitor = km_ResourceMonitor()
        monitor.start()
        try:
            started = time.perf_counter()
            scatter_started = time.perf_counter()
            # Replicate chunks across workers before exposing the cluster for fault injection
            chunk_futures = client.scatter(chunks, broadcast=True)
            scatter_time = time.perf_counter() - scatter_started
            with active_dask_client(client, allow_kill=(n_workers >= 2)):
                centers = km_pick_initial_centers(data, k, seed)
                data_variance = float(data.var(axis=0).mean())
                inertia = 0.0
                counts = np.zeros(k, dtype=np.int64)
                converged = False
                iterations = 0
                task_count = 0
                overhead = scatter_time
                for iteration in range(1, max_iter + 1):
                    step_started = time.perf_counter()
                    futures = [client.submit(km_run_task, chunk_future, centers, pure=False, retries=retries) for chunk_future in chunk_futures]
                    partials = client.gather(futures)
                    step_wall = time.perf_counter() - step_started
                    task_count += len(partials)
                    overhead += km_estimate_parallel_overhead(step_wall, partials, n_workers)
                    new_centers, inertia, counts = km_combine_partials(partials, centers)
                    iterations = iteration
                    converged = km_has_converged(centers, new_centers, tol, data_variance)
                    centers = new_centers
                    if converged:
                        break
                final_futures = [client.submit(km_run_task, chunk_future, centers, pure=False, retries=retries) for chunk_future in chunk_futures]
                final_partials = client.gather(final_futures)
                task_count += len(final_partials)
                inertia, counts = km_final_metrics(final_partials, centers)
                elapsed = time.perf_counter() - started
        finally:
            cpu, memory = monitor.stop()
        return km_make_result('distributed', params, centers, inertia, iterations, converged, counts, elapsed, startup, overhead, cpu, memory, n_workers, task_count, baseline_time)
    finally:
        client.close()
        cluster.close()
km_RUN_FIELDS = ['experiment', 'repetition', 'mode', 'n_points', 'k', 'workers', 'chunk_size', 'execution_time_s', 'startup_time_s', 'parallel_overhead_estimate_s', 'memory_usage_mb', 'cpu_usage_percent', 'iterations', 'converged', 'inertia', 'completed_tasks', 'status', 'speedup', 'efficiency']

def km_flatten_result(experiment, repetition, result):
    p = result['parameters']
    m = result['metrics']
    r = result['result']
    w = result['worker_info']
    return {'experiment': experiment, 'repetition': repetition, 'mode': result['execution_mode'], 'n_points': p['n_points'], 'k': p['k'], 'workers': w['workers'], 'chunk_size': p.get('chunk_size', ''), 'execution_time_s': m['execution_time'], 'startup_time_s': r['startup_time'], 'parallel_overhead_estimate_s': m['parallel_overhead_estimate_seconds'], 'memory_usage_mb': m['memory_usage_mb'], 'cpu_usage_percent': m['cpu_usage_percent'], 'iterations': r['iterations'], 'converged': r['converged'], 'inertia': r['inertia'], 'completed_tasks': w['completed_tasks'], 'status': result['status'], 'speedup': m['speedup'], 'efficiency': m['efficiency']}

def km_run_benchmark_setting(data, k, experiment, repetitions=3, worker_counts=(1, 2, 4, 8), chunk_sizes=(10000,), include_dask=True, seed=42, max_iter=100, tol=0.0001):
    if repetitions < 1:
        raise ValueError('repetitions must be at least 1.')
    records = []
    sequential_times = []
    for rep in range(1, repetitions + 1):
        seq = km_run_sequential(data, k, max_iter=max_iter, tol=tol, seed=seed)
        sequential_times.append(seq['metrics']['execution_time'])
        records.append(km_flatten_result(experiment, rep, seq))
    baseline = float(np.mean(sequential_times))
    for chunk_size in chunk_sizes:
        for workers in worker_counts:
            for rep in range(1, repetitions + 1):
                multi = km_run_multicore(data, k, n_workers=int(workers), chunk_size=int(chunk_size), max_iter=max_iter, tol=tol, seed=seed, baseline_time=baseline)
                records.append(km_flatten_result(experiment, rep, multi))
                if include_dask:
                    distributed = km_run_distributed(data, k, n_workers=int(workers), chunk_size=int(chunk_size), max_iter=max_iter, tol=tol, seed=seed, baseline_time=baseline)
                    records.append(km_flatten_result(experiment, rep, distributed))
    return records

def km_save_benchmark_results(records, output_prefix='kmeans_results'):
    if not records:
        raise ValueError('No benchmark records to save.')
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    runs_path = str(prefix) + '_runs.csv'
    summary_path = str(prefix) + '_summary.csv'
    frame = pd.DataFrame(records)
    frame.to_csv(runs_path, index=False)
    numeric_columns = ['execution_time_s', 'startup_time_s', 'parallel_overhead_estimate_s', 'memory_usage_mb', 'cpu_usage_percent', 'iterations', 'inertia', 'completed_tasks', 'speedup', 'efficiency']
    group_columns = ['experiment', 'mode', 'n_points', 'k', 'workers', 'chunk_size']
    summary = frame.groupby(group_columns, dropna=False)[numeric_columns].agg(['mean', 'std']).reset_index()
    summary.columns = ['_'.join((str(part) for part in col if str(part) != '')) if isinstance(col, tuple) else col for col in summary.columns]
    summary.to_csv(summary_path, index=False)
    return (runs_path, summary_path)

def km_run_size_experiments(repetitions=3, workers=(1, 2, 4, 8), include_dask=True, output_prefix='results/kmeans_size'):
    all_records = []
    for n_points in (10000, 100000, 1000000):
        data = km_generate_dataset(n_points, n_features=2, n_clusters=5, seed=42)
        records = km_run_benchmark_setting(data, k=5, experiment='dataset_size', repetitions=repetitions, worker_counts=workers, chunk_sizes=(10000,), include_dask=include_dask, seed=42)
        all_records.extend(records)
    return km_save_benchmark_results(all_records, output_prefix)

def km_run_cluster_experiments(repetitions=3, workers=(1, 2, 4, 8), include_dask=True, output_prefix='results/kmeans_k'):
    data = km_generate_dataset(100000, n_features=2, n_clusters=20, seed=42)
    all_records = []
    for k in (3, 5, 10, 20):
        all_records.extend(km_run_benchmark_setting(data, k=k, experiment='cluster_count', repetitions=repetitions, worker_counts=workers, chunk_sizes=(10000,), include_dask=include_dask, seed=42))
    return km_save_benchmark_results(all_records, output_prefix)

def km_run_worker_experiments(repetitions=3, max_workers=None, include_dask=True, output_prefix='results/kmeans_workers'):
    if max_workers is None:
        max_workers = max(1, min(os.cpu_count() or 1, 8))
    worker_counts = sorted(set((w for w in (1, 2, 4, 8, max_workers) if 1 <= w <= max_workers)))
    data = km_generate_dataset(1000000, n_features=2, n_clusters=5, seed=42)
    records = km_run_benchmark_setting(data, k=5, experiment='worker_count', repetitions=repetitions, worker_counts=worker_counts, chunk_sizes=(10000,), include_dask=include_dask, seed=42)
    return km_save_benchmark_results(records, output_prefix)

def km_run_chunk_experiments(repetitions=3, workers=(1, 2, 4, 8), include_dask=True, output_prefix='results/kmeans_chunks'):
    data = km_generate_dataset(100000, n_features=2, n_clusters=5, seed=42)
    records = km_run_benchmark_setting(data, k=5, experiment='chunk_size', repetitions=repetitions, worker_counts=workers, chunk_sizes=(100, 1000, 10000, 50000), include_dask=include_dask, seed=42)
    return km_save_benchmark_results(records, output_prefix)