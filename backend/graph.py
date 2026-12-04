import os
import math
import time
import threading

from multiprocessing import Pool, RawArray

import numpy as np
import psutil

try:
    from dask.distributed import Client, LocalCluster
    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False
gr_SEED = 42
gr_TASK_RETRIES = 1
gr_DEFAULT_CHUNK = 10000

gr_ALGORITHMS = (
    'bfs',
    'shortest_path',
    'pagerank',
    'degree_centrality'
)

gr_DEFAULT_PARAMS = {
    'source': None,
    'damping': 0.85,
    'tol': 1e-08,
    'max_iter': 100,
    'n_top': 5,
    'n_sources': 1,
    'sources_per_task': 1,
    'seed': gr_SEED,
    'balance': 'nodes'
}


def gr_full_params(overrides=None):
    p = dict(gr_DEFAULT_PARAMS)
    if overrides:
        p.update(overrides)
    gr_validate_params(p)
    return p

def gr_validate_params(p):
    if not 0.0 < float(p['damping']) < 1.0:
        raise ValueError('damping must be between 0 and 1')
    if not np.isfinite(p['tol']) or p['tol'] <= 0:
        raise ValueError('tol must be positive and finite')
    if int(p['max_iter']) < 1 or int(p['n_top']) < 1:
        raise ValueError('max_iter and n_top must be positive')
    if int(p['n_sources']) < 1 or int(p['sources_per_task']) < 1:
        raise ValueError('n_sources and sources_per_task must be positive')
    if p['balance'] not in ('nodes', 'edges'):
        raise ValueError("balance must be 'nodes' or 'edges'")

class gr_Graph:

    def __init__(self, n, labels, directed, out_indptr, out_indices, out_weights, in_indptr, in_indices):
        self.n = int(n)
        self.labels = labels
        self.directed = bool(directed)
        self.out_indptr = np.asarray(out_indptr, dtype=np.int64)
        self.out_indices = np.asarray(out_indices, dtype=np.int64)
        self.out_weights = np.asarray(out_weights, dtype=np.float64)
        self.in_indptr = np.asarray(in_indptr, dtype=np.int64)
        self.in_indices = np.asarray(in_indices, dtype=np.int64)
        self._label_to_id = {v: i for i, v in enumerate(labels)} if labels is not None else None
        self._validate_structure()

    def _validate_structure(self):
        if self.n < 1:
            raise ValueError('A graph must contain at least one node')
        for name, ptr, indices in (('out', self.out_indptr, self.out_indices), ('in', self.in_indptr, self.in_indices)):
            if len(ptr) != self.n + 1 or ptr[0] != 0:
                raise ValueError(f'Invalid {name}_indptr shape')
            if np.any(np.diff(ptr) < 0) or ptr[-1] != len(indices):
                raise ValueError(f'Invalid {name} CSR index pointers')
            if len(indices) and (indices.min() < 0 or indices.max() >= self.n):
                raise ValueError(f'Invalid {name} neighbor index')
        if len(self.out_indices) != len(self.out_weights):
            raise ValueError('Edge indices and weights have different lengths')
        if not np.all(np.isfinite(self.out_weights)) or np.any(self.out_weights < 0):
            raise ValueError('Weights must be finite and non-negative')
        if len(self.in_indices) != len(self.out_indices):
            raise ValueError('Incoming and outgoing edge counts do not match')

    @property
    def n_edges(self):
        arcs = len(self.out_indices)
        return arcs if self.directed else arcs // 2

    def label(self, i):
        return str(int(i)) if self.labels is None else self.labels[int(i)]

    def node_id(self, name):
        if self.labels is None:
            try:
                i = int(name)
            except (TypeError, ValueError):
                raise ValueError(f'Unknown node: {name}')
        else:
            i = self._label_to_id.get(str(name), -1)
        if not 0 <= i < self.n:
            raise ValueError(f"Node '{name}' is not in the graph")
        return int(i)

    def __getstate__(self):
        state = dict(self.__dict__)
        state['labels'] = None
        state['_label_to_id'] = None
        return state

def gr_build_graph(src, dst, weights, labels=None, directed=False, n=None):
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    if not src.ndim == dst.ndim == w.ndim == 1:
        raise ValueError('src, dst and weights must be one-dimensional')
    if not len(src) == len(dst) == len(w):
        raise ValueError('src, dst and weights must have equal lengths')
    if n is None:
        n = len(labels) if labels is not None else int(max(src.max(initial=-1), dst.max(initial=-1))) + 1
    n = int(n)
    if n < 1:
        raise ValueError('n must be positive')
    if len(src) and (src.min() < 0 or dst.min() < 0 or src.max() >= n or (dst.max() >= n)):
        raise ValueError('Node index outside graph range')
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError('Weights must be finite and non-negative')
    keep = src != dst
    src, dst, w = (src[keep], dst[keep], w[keep])
    if not directed:
        src, dst, w = (np.concatenate([src, dst]), np.concatenate([dst, src]), np.concatenate([w, w]))
    if len(src):
        key = src * np.int64(n) + dst
        order = np.lexsort((w, key))
        key, src, dst, w = (key[order], src[order], dst[order], w[order])
        first = np.ones(len(key), dtype=bool)
        first[1:] = key[1:] != key[:-1]
        src, dst, w = (src[first], dst[first], w[first])
    out_indptr = np.zeros(n + 1, dtype=np.int64)
    if len(src):
        np.cumsum(np.bincount(src, minlength=n), out=out_indptr[1:])
    if directed:
        if len(dst):
            order = np.argsort(dst, kind='stable')
            in_indices = src[order]
            in_indptr = np.zeros(n + 1, dtype=np.int64)
            np.cumsum(np.bincount(dst, minlength=n), out=in_indptr[1:])
        else:
            in_indices = np.empty(0, dtype=np.int64)
            in_indptr = np.zeros(n + 1, dtype=np.int64)
    else:
        in_indptr, in_indices = (out_indptr, dst)
    return gr_Graph(n, labels, directed, out_indptr, dst, w, in_indptr, in_indices)

def gr_generate_graph(n_nodes, n_edges, directed=False, seed=gr_SEED, shuffle_ids=True):
    n_nodes, n_edges = (int(n_nodes), int(n_edges))
    if n_nodes < 1 or n_edges < 0:
        raise ValueError('n_nodes must be positive and n_edges non-negative')
    rng = np.random.default_rng(seed)
    src = rng.integers(0, n_nodes, n_edges, dtype=np.int64)
    dst = np.minimum((n_nodes * rng.random(n_edges) ** 2).astype(np.int64), n_nodes - 1)
    order = rng.permutation(n_nodes) if shuffle_ids else np.arange(n_nodes)
    weights = rng.integers(1, 11, n_edges).astype(np.float64)
    return gr_build_graph(order[src], order[dst], weights, None, directed, n_nodes)

def gr_load_graph(path, directed=False, header=False):
    ids, labels, src, dst, weights = ({}, [], [], [], [])
    with open(path, encoding='utf-8-sig') as f:
        if header:
            next(f, None)
        for line_no, line in enumerate(f, start=2 if header else 1):
            line = line.strip()
            if not line or line.startswith(('#', '%')):
                continue
            parts = line.replace(',', ' ').replace(';', ' ').split()
            if len(parts) < 2:
                raise ValueError(f'Malformed edge at line {line_no}: expected source target [weight]')
            for name in parts[:2]:
                if name not in ids:
                    ids[name] = len(labels)
                    labels.append(name)
            try:
                weight = float(parts[2]) if len(parts) >= 3 else 1.0
            except ValueError:
                raise ValueError(f'Invalid edge weight at line {line_no}')
            if not np.isfinite(weight) or weight < 0:
                raise ValueError(f'Invalid non-negative finite weight required at line {line_no}')
            src.append(ids[parts[0]])
            dst.append(ids[parts[1]])
            weights.append(weight)
    if not labels:
        raise ValueError('The edge-list file contains no edges')
    return gr_build_graph(src, dst, weights, labels, directed, len(labels))

def gr_edge_cuts(cumulative, n_items, chunk):
    if n_items <= 0:
        return []
    total_edges = int(cumulative[-1]) if len(cumulative) else 0
    if total_edges == 0:
        return [(a, min(a + chunk, n_items)) for a in range(0, n_items, chunk)]
    n_chunks = max(1, math.ceil(n_items / chunk))
    targets = np.linspace(0, total_edges, n_chunks + 1)[1:-1]
    cuts = np.searchsorted(cumulative, targets, side='left')
    bounds = [0] + [int(c) for c in cuts] + [n_items]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]

def gr_split_range(n, chunk, cumulative_edges=None):
    if n <= 0:
        return []
    if chunk is None:
        return [(0, n)]
    if chunk < 1:
        raise ValueError('chunk_size must be positive')
    if cumulative_edges is not None:
        return gr_edge_cuts(cumulative_edges, n, chunk)
    return [(a, min(a + chunk, n)) for a in range(0, n, chunk)]

def gr_split_array(items, chunk, indptr=None):
    items = np.asarray(items, dtype=np.int64)
    if len(items) == 0:
        return []
    if chunk is None:
        return [items]
    if chunk < 1:
        raise ValueError('chunk_size must be positive')
    if indptr is not None and len(items) > chunk:
        degrees = indptr[items + 1] - indptr[items]
        cumulative = np.concatenate([[0], np.cumsum(degrees, dtype=np.int64)])
        return [items[a:b] for a, b in gr_edge_cuts(cumulative, len(items), chunk)]
    return [items[a:a + chunk] for a in range(0, len(items), chunk)]

def gr_edge_positions(indptr, nodes):
    nodes = np.asarray(nodes, dtype=np.int64)
    starts = indptr[nodes]
    counts = indptr[nodes + 1] - starts
    owner = np.repeat(np.arange(len(nodes), dtype=np.int64), counts)
    if int(counts.sum()) == 0:
        return (np.empty(0, dtype=np.int64), owner)
    offsets = starts - (np.cumsum(counts) - counts)
    positions = np.arange(int(counts.sum()), dtype=np.int64) + np.repeat(offsets, counts)
    return (positions, owner)

def gr_best_per_target(targets, distances):
    if len(targets) == 0:
        return (targets, distances)
    order = np.lexsort((distances, targets))
    t, d = (targets[order], distances[order])
    first = np.ones(len(t), dtype=bool)
    first[1:] = t[1:] != t[:-1]
    return (t[first], d[first])

def gr_bfs_chunk(g, nodes, shared):
    positions, _ = gr_edge_positions(g.out_indptr, nodes)
    return np.unique(g.out_indices[positions])

def gr_shortest_path_chunk(g, task, shared):
    nodes, node_dist = task
    positions, owner = gr_edge_positions(g.out_indptr, nodes)
    candidates = node_dist[owner] + g.out_weights[positions]
    return gr_best_per_target(g.out_indices[positions], candidates)

def gr_bfs_local(g, source):
    dist = np.full(g.n, -1, dtype=np.int64)
    dist[source] = 0
    frontier = np.array([source], dtype=np.int64)
    while len(frontier):
        positions, _ = gr_edge_positions(g.out_indptr, frontier)
        found = np.unique(g.out_indices[positions])
        found = found[dist[found] == -1]
        dist[found] = dist[frontier].max() + 1 if len(frontier) else 0
        frontier = found
    reached = dist >= 0
    return (int(reached.sum()), float(dist.max()), float(dist[reached].sum()))

def gr_shortest_path_local(g, source):
    dist = np.full(g.n, np.inf, dtype=np.float64)
    dist[source] = 0.0
    frontier = np.array([source], dtype=np.int64)
    while len(frontier):
        positions, owner = gr_edge_positions(g.out_indptr, frontier)
        targets, candidates = gr_best_per_target(g.out_indices[positions], dist[frontier][owner] + g.out_weights[positions])
        better = candidates < dist[targets]
        targets, candidates = (targets[better], candidates[better])
        dist[targets] = candidates
        frontier = targets
    found = np.isfinite(dist)
    return (int(found.sum()), float(dist[found].max()), float(dist[found].sum()))

def gr_multi_bfs_chunk(g, sources, shared):
    return [gr_bfs_local(g, int(s)) for s in sources]

def gr_multi_shortest_path_chunk(g, sources, shared):
    return [gr_shortest_path_local(g, int(s)) for s in sources]

def gr_degree_chunk(g, task, shared):
    a, b = task
    return (a, np.diff(g.out_indptr[a:b + 1]), np.diff(g.in_indptr[a:b + 1]))

def gr_pagerank_chunk(g, task, shared):
    a, b = task
    counts = np.diff(g.in_indptr[a:b + 1])
    rows = np.repeat(np.arange(b - a, dtype=np.int64), counts)
    values = shared[g.in_indices[g.in_indptr[a]:g.in_indptr[b]]]
    return (a, np.bincount(rows, weights=values, minlength=b - a))

def gr_pick_source(g, params):
    if params['source'] is None:
        return int(np.argmax(np.diff(g.out_indptr)))
    return g.node_id(params['source'])

def gr_pick_sources(g, params):
    rng = np.random.default_rng(params['seed'])
    candidates = np.flatnonzero(np.diff(g.out_indptr) > 0)
    if len(candidates) == 0:
        candidates = np.arange(g.n)
    chosen = rng.choice(candidates, min(int(params['n_sources']), len(candidates)), replace=False)
    return np.sort(chosen).astype(np.int64)

def gr_edge_balance(params, indptr):
    return indptr if params['balance'] == 'edges' else None

def gr_process_tree_snapshot(root):
    procs = [root]
    try:
        procs += root.children(recursive=True)
    except psutil.Error:
        pass
    cpu_times, memory = ({}, 0)
    for proc in procs:
        try:
            cpu_times[proc.pid] = sum(proc.cpu_times()[:2])
            try:
                memory += proc.memory_full_info().uss
            except (psutil.Error, AttributeError):
                memory += proc.memory_info().rss
        except psutil.Error:
            continue
    return (cpu_times, memory)

def gr_start_monitor():
    monitor = {'running': True, 'cpu': [], 'memory': [], 'thread': None}
    root = psutil.Process()
    cpu_count = max(os.cpu_count() or 1, 1)

    def sample():
        prev_times, prev_mem = gr_process_tree_snapshot(root)
        prev_t = time.perf_counter()
        while monitor['running']:
            time.sleep(0.15)
            now = time.perf_counter()
            cur_times, cur_mem = gr_process_tree_snapshot(root)
            elapsed = max(now - prev_t, 1e-09)
            cpu_delta = sum((cur_times.get(pid, 0.0) - old for pid, old in prev_times.items() if cur_times.get(pid, 0.0) >= old))
            monitor['cpu'].append(100.0 * cpu_delta / (elapsed * cpu_count))
            monitor['memory'].append(cur_mem / 1024 ** 2)
            prev_times, prev_t = (cur_times, now)
    monitor['thread'] = threading.Thread(target=sample, daemon=True)
    monitor['thread'].start()
    return monitor

def gr_stop_monitor(monitor):
    _, memory = gr_process_tree_snapshot(psutil.Process())
    monitor['memory'].append(memory / 1024 ** 2)
    monitor['running'] = False
    monitor['thread'].join()
    cpu = float(np.mean(monitor['cpu'])) if monitor['cpu'] else 0.0
    peak_memory = float(max(monitor['memory'])) if monitor['memory'] else 0.0
    return (cpu, peak_memory)

def gr_worker_times(good, worker_ids):
    per_worker = {str(pid): 0.0 for pid in worker_ids}
    for _, duration, pid, _ in good:
        key = str(pid)
        per_worker[key] = per_worker.get(key, 0.0) + duration
    if not per_worker:
        return ({}, 1.0)
    values = list(per_worker.values())
    avg = sum(values) / len(values)
    return (per_worker, max(values) / avg if avg > 0 else 1.0)

class gr_Steps:

    def __init__(self, n_workers, worker_ids=None, count_residual=True):
        self.n_workers = n_workers
        self.worker_ids = worker_ids or []
        self.count_residual = count_residual
        self.good = []
        self.failed = 0
        self.retries = 0
        self.parallel_residual_seconds = 0.0
        self.log = []

    def add(self, outputs, wall, n_tasks, retries=0):
        good = [o for o in outputs if o is not None and o[3] is None]
        failed = n_tasks - len(good)
        self.good.extend(good)
        self.failed += failed
        self.retries += retries
        max_task = max((o[1] for o in good), default=0.0)
        residual = max(float(wall) - max_task, 0.0) if self.count_residual and good else 0.0
        self.parallel_residual_seconds += residual
        self.log.append({'tasks': int(n_tasks), 'completed': len(good), 'failed': int(failed), 'retries': int(retries), 'wall_seconds': float(wall), 'slowest_task_seconds': float(max_task), 'parallel_residual_seconds': float(residual)})
        if failed:
            return None
        return [o[0] for o in good]

def gr_run_task(fn, graph, task, shared=None):
    start = time.perf_counter()
    try:
        value = fn(graph, task, shared)
        return (value, time.perf_counter() - start, os.getpid(), None)
    except Exception as exc:
        return (None, time.perf_counter() - start, os.getpid(), f'{type(exc).__name__}: {exc}')
gr__G = None
gr__SHARED = None

def gr__init_worker(graph, raw):
    global gr__G, gr__SHARED
    gr__G = graph
    gr__SHARED = np.frombuffer(raw, dtype=np.float64) if raw is not None else None

def gr__warm_worker(_):
    return os.getpid()

def gr__run_pool_task(payload):
    fn, task, uses_shared = payload
    return gr_run_task(fn, gr__G, task, gr__SHARED if uses_shared else None)

def gr__dask_worker_pid():
    return os.getpid()

def gr_execute_with_retries(executor, tasks, retries):
    outputs = [None] * len(tasks)
    pending = list(range(len(tasks)))
    retry_count = 0
    for attempt in range(retries + 1):
        if not pending:
            break
        batch = executor([tasks[i] for i in pending])
        next_pending = []
        for idx, result in zip(pending, batch):
            if result is not None and result[3] is None:
                outputs[idx] = result
            else:
                next_pending.append(idx)
        if attempt < retries:
            retry_count += len(next_pending)
        pending = next_pending
    return (outputs, retry_count)

def gr_make_info(graph, algorithm, params, n_workers=None, chunk_size=None):
    info = {'n_nodes': graph.n, 'n_edges': graph.n_edges, 'directed': graph.directed, 'balance': params['balance']}
    if n_workers is not None:
        info.update({'n_workers': int(n_workers), 'chunk_size': int(chunk_size)})
    if algorithm in ('bfs', 'shortest_path'):
        info.update({'source': params['source'], 'n_sources': params['n_sources']})
    if algorithm == 'pagerank':
        info.update({'damping': params['damping'], 'tol': params['tol'], 'max_iter': params['max_iter']})
    return info

def gr_make_result(algorithm, mode, info, stats, iterations, converged, steps, elapsed, startup, cpu, memory, n_workers, worker_ids, baseline_time, status):
    per_worker, imbalance = gr_worker_times(steps.good, worker_ids)
    speedup = baseline_time / elapsed if baseline_time is not None and elapsed > 0 and (mode != 'sequential') else None
    efficiency = speedup / n_workers if speedup is not None and n_workers else None
    if steps.failed and status == 'completed':
        status = 'failed'
    return {'algorithm': algorithm, 'execution_mode': mode, 'parameters': info, 'metrics': {'execution_time': float(elapsed), 'startup_time': float(startup), 'total_time': float(elapsed + startup), 'memory_usage_mb': float(memory), 'cpu_usage_machine_percent': float(cpu), 'speedup_compute_only': speedup, 'parallel_efficiency': efficiency, 'parallel_residual_seconds': float(steps.parallel_residual_seconds)}, 'result': {**stats, 'iterations': int(iterations), 'converged': bool(converged), 'task_times': [x[1] for x in steps.good], 'worker_times': per_worker, 'load_imbalance': float(imbalance), 'step_log': steps.log}, 'worker_info': {'total_workers': int(n_workers), 'active_workers': sum((v > 0 for v in per_worker.values())), 'completed_tasks': len(steps.good), 'failed_tasks': int(steps.failed), 'retried_tasks': int(steps.retries)}, 'status': status}

def gr_drive_many_sources(g, algorithm, step, chunk, params):
    sources = gr_pick_sources(g, params)
    per_task = params['sources_per_task']
    fn = gr_multi_bfs_chunk if algorithm == 'bfs' else gr_multi_shortest_path_chunk
    parts = step(fn, gr_split_array(sources, per_task))
    if parts is None:
        status, results = ('failed', [])
    else:
        status = 'completed'
        results = [r for part in parts for r in part]
    reached = sum((r[0] for r in results))
    key = 'max_depth' if algorithm == 'bfs' else 'max_distance'
    stats = {'source_ids': [int(x) for x in sources], 'source_nodes': [g.label(int(x)) for x in sources], 'n_sources': len(sources), 'searches_done': len(results), 'reached': reached, 'avg_reached_per_search': reached / max(len(results), 1), key: max((r[1] for r in results), default=0.0), 'distance_sum': float(sum((r[2] for r in results))), 'avg_distance_per_reached_node': float(sum((r[2] for r in results)) / max(reached, 1))}
    return (stats, 1, status == 'completed', status)

def gr_drive_degree(g, step, chunk, params):
    out_deg = np.zeros(g.n, dtype=np.int64)
    in_deg = np.zeros(g.n, dtype=np.int64)
    parts = step(gr_degree_chunk, gr_split_range(g.n, chunk, gr_edge_balance(params, g.out_indptr)))
    if parts is None:
        status = 'failed'
    else:
        status = 'completed'
        for a, out_part, in_part in parts:
            out_deg[a:a + len(out_part)] = out_part
            in_deg[a:a + len(in_part)] = in_part
    top = np.argsort(-out_deg, kind='stable')[:min(params['n_top'], g.n)]
    scale = max(g.n - 1, 1)
    total_degree = out_deg + in_deg if g.directed else out_deg
    stats = {
        'n_nodes': g.n, 'n_edges': g.n_edges,
        'degree_sum': int(out_deg.sum()),
        'max_out_degree': int(out_deg.max(initial=0)),
        'max_in_degree': int(in_deg.max(initial=0)),
        'avg_out_degree': float(out_deg.mean()),
        'out_degree': out_deg.tolist(),
        'in_degree': in_deg.tolist(),
        'out_degree_centrality': (out_deg / scale).tolist(),
        'in_degree_centrality': (in_deg / scale).tolist(),
        'degree_centrality': (total_degree / scale).tolist(),
        'top_ids': [int(i) for i in top],
        'top_nodes': [g.label(i) for i in top],
        'top_scores': [float(out_deg[i] / scale) for i in top]
    }
    return (stats, 1, status == 'completed', status)

def gr_drive_bfs(g, step, chunk, params):
    if params['n_sources'] > 1:
        return gr_drive_many_sources(g, 'bfs', step, chunk, params)
    source = gr_pick_source(g, params)
    dist = np.full(g.n, -1, dtype=np.int64)
    dist[source] = 0
    frontier = np.array([source], dtype=np.int64)
    level, status = (0, 'completed')
    while len(frontier):
        parts = step(gr_bfs_chunk, gr_split_array(frontier, chunk, gr_edge_balance(params, g.out_indptr)))
        if parts is None:
            status = 'failed'
            break
        found = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        found = np.unique(found[dist[found] == -1])
        level += 1
        dist[found] = level
        frontier = found
    reached = dist >= 0
    stats = {'source': g.label(source), 'source_id': source,
             'distances': dist.tolist(), 'reached': int(reached.sum()),
             'max_depth': int(dist.max()),
             'distance_sum': float(dist[reached].sum()),
             'avg_distance': float(dist[reached].mean())}
    return (stats, level, status == 'completed', status)

def gr_drive_shortest_path(g, step, chunk, params):
    if params['n_sources'] > 1:
        return gr_drive_many_sources(g, 'shortest_path', step, chunk, params)
    source = gr_pick_source(g, params)
    dist = np.full(g.n, np.inf, dtype=np.float64)
    dist[source] = 0.0
    frontier = np.array([source], dtype=np.int64)
    rounds, status = (0, 'completed')
    while len(frontier):
        tasks = [(nodes, dist[nodes]) for nodes in gr_split_array(frontier, chunk, gr_edge_balance(params, g.out_indptr))]
        parts = step(gr_shortest_path_chunk, tasks)
        if parts is None:
            status = 'failed'
            break
        if not parts:
            break
        nonempty = [p for p in parts if len(p[0])]
        if not nonempty:
            break
        nodes, candidates = gr_best_per_target(np.concatenate([p[0] for p in nonempty]), np.concatenate([p[1] for p in nonempty]))
        better = candidates < dist[nodes]
        nodes, candidates = (nodes[better], candidates[better])
        dist[nodes] = candidates
        frontier = nodes
        rounds += 1
    found = np.isfinite(dist)
    stats = {'source': g.label(source), 'source_id': source,
             'distances': dist.tolist(), 'reached': int(found.sum()),
             'max_distance': float(dist[found].max()),
             'distance_sum': float(dist[found].sum()),
             'avg_distance': float(dist[found].mean())}
    return (stats, rounds, status == 'completed', status)

def gr_drive_pagerank(g, step, publish, chunk, params):
    n, damping = (g.n, float(params['damping']))
    out_degree = np.diff(g.out_indptr).astype(np.float64)
    has_out = out_degree > 0
    dangling = ~has_out
    ranks = np.full(n, 1.0 / n, dtype=np.float64)
    ranges = gr_split_range(n, chunk, gr_edge_balance(params, g.in_indptr))
    iteration, diff, converged, status = (0, float('inf'), False, 'completed')
    for iteration in range(1, int(params['max_iter']) + 1):
        contribution = np.zeros(n, dtype=np.float64)
        contribution[has_out] = ranks[has_out] / out_degree[has_out]
        shared = publish(contribution)
        parts = step(gr_pagerank_chunk, ranges, shared)
        if parts is None:
            status, iteration = ('failed', iteration - 1)
            break
        incoming = np.zeros(n, dtype=np.float64)
        for start, values in parts:
            incoming[start:start + len(values)] = values
        base = (1.0 - damping) / n + damping * ranks[dangling].sum() / n
        new_ranks = base + damping * incoming
        diff = float(np.abs(new_ranks - ranks).sum())
        ranks = new_ranks
        converged = diff < params['tol']
        if converged:
            break
    if status == 'completed' and (not converged):
        status = 'max_iterations'
    top = np.argsort(-ranks, kind='stable')[:min(params['n_top'], n)]
    stats = {'rank_sum': float(ranks.sum()), 'final_change': float(diff),
             'pagerank': ranks.tolist(),
             'top_ids': [int(i) for i in top],
             'top_nodes': [g.label(i) for i in top],
             'top_scores': [float(ranks[i]) for i in top]}
    return (stats, iteration, converged, status)

def gr_run_sequential(graph, algorithm, params=None):
    if algorithm not in gr_ALGORITHMS:
        raise ValueError(f'algorithm must be one of {gr_ALGORITHMS}')
    model = gr_full_params(params)
    info = gr_make_info(graph, algorithm, model)
    steps = gr_Steps(1)

    def step(fn, tasks, shared=None):
        start = time.perf_counter()
        outputs = [gr_run_task(fn, graph, task, shared) for task in tasks]
        return steps.add(outputs, time.perf_counter() - start, len(tasks))

    def publish(vector):
        return vector
    monitor = gr_start_monitor()
    start = time.perf_counter()
    try:
        if algorithm == 'bfs':
            stats, iters, conv, status = gr_drive_bfs(graph, step, None, model)
        elif algorithm == 'shortest_path':
            stats, iters, conv, status = gr_drive_shortest_path(graph, step, None, model)
        elif algorithm == 'pagerank':
            stats, iters, conv, status = gr_drive_pagerank(graph, step, publish, None, model)
        else:
            stats, iters, conv, status = gr_drive_degree(graph, step, None, model)
    finally:
        elapsed = time.perf_counter() - start
        cpu, memory = gr_stop_monitor(monitor)
    return gr_make_result(algorithm, 'sequential', info, stats, iters, conv, steps, elapsed, 0.0, cpu, memory, 1, [os.getpid()], None, status)

def gr_run_multicore(graph, algorithm, n_workers=4, chunk_size=gr_DEFAULT_CHUNK, params=None, baseline_time=None, task_retries=gr_TASK_RETRIES):
    if algorithm not in gr_ALGORITHMS:
        raise ValueError(f'algorithm must be one of {gr_ALGORITHMS}')
    if n_workers < 1 or chunk_size < 1:
        raise ValueError('n_workers and chunk_size must be positive')
    model = gr_full_params(params)
    info = gr_make_info(graph, algorithm, model, n_workers, chunk_size)
    raw = RawArray('d', graph.n) if algorithm == 'pagerank' else None
    startup_start = time.perf_counter()
    pool = Pool(n_workers, initializer=gr__init_worker, initargs=(graph, raw))
    try:
        worker_ids = pool.map(gr__warm_worker, range(n_workers), chunksize=1)
        startup = time.perf_counter() - startup_start
        shared_view = np.frombuffer(raw, dtype=np.float64) if raw is not None else None
        steps = gr_Steps(n_workers, worker_ids)

        def publish(vector):
            shared_view[:] = vector
            return True

        def step(fn, tasks, shared=None):
            start = time.perf_counter()

            def execute(batch):
                payloads = [(fn, task, shared is not None) for task in batch]
                return pool.map(gr__run_pool_task, payloads, chunksize=1)
            outputs, retries = gr_execute_with_retries(execute, tasks, task_retries)
            return steps.add(outputs, time.perf_counter() - start, len(tasks), retries)
        monitor = gr_start_monitor()
        start = time.perf_counter()
        try:
            if algorithm == 'bfs':
                stats, iters, conv, status = gr_drive_bfs(graph, step, chunk_size, model)
            elif algorithm == 'shortest_path':
                stats, iters, conv, status = gr_drive_shortest_path(graph, step, chunk_size, model)
            elif algorithm == 'pagerank':
                stats, iters, conv, status = gr_drive_pagerank(graph, step, publish, chunk_size, model)
            else:
                stats, iters, conv, status = gr_drive_degree(graph, step, chunk_size, model)
        finally:
            elapsed = time.perf_counter() - start
            cpu, memory = gr_stop_monitor(monitor)
    finally:
        pool.close()
        pool.join()
    return gr_make_result(algorithm, 'multiprocessing', info, stats, iters, conv, steps, elapsed, startup, cpu, memory, n_workers, worker_ids, baseline_time, status)

def gr_run_distributed(graph, algorithm, n_workers=4, chunk_size=gr_DEFAULT_CHUNK, params=None, baseline_time=None, task_retries=gr_TASK_RETRIES):
    if not DASK_AVAILABLE:
        raise ImportError('Install Dask with: pip install "dask[distributed]"')
    if algorithm not in gr_ALGORITHMS:
        raise ValueError(f'algorithm must be one of {gr_ALGORITHMS}')
    if n_workers < 1 or chunk_size < 1:
        raise ValueError('n_workers and chunk_size must be positive')
    model = gr_full_params(params)
    info = gr_make_info(graph, algorithm, model, n_workers, chunk_size)
    from backend.common import active_dask_client
    startup_start = time.perf_counter()
    cluster = LocalCluster(n_workers=n_workers, threads_per_worker=1, processes=True, dashboard_address=None)
    client = Client(cluster)
    try:
        graph_future = client.scatter(graph, broadcast=True, hash=False)
        worker_map = client.run(gr__dask_worker_pid)
        worker_ids = list(worker_map.values())
        startup = time.perf_counter() - startup_start
        steps = gr_Steps(n_workers, worker_ids)

        raw_shared = {}

        def publish(vector):
            raw_shared.clear()
            try:
                fut = client.scatter(vector, broadcast=True, hash=False)
            except Exception:
                time.sleep(0.2)
                fut = client.scatter(vector, broadcast=True, hash=False)
            raw_shared[id(fut)] = vector
            return fut

        def step(fn, tasks, shared=None):
            start = time.perf_counter()
            cur_shared = [shared]

            def execute(batch):
                futures = [client.submit(gr_run_task, fn, graph_future, task, cur_shared[0], pure=False, retries=task_retries) for task in batch]
                results = []
                for future in futures:
                    try:
                        results.append(future.result())
                    except Exception:
                        results.append(None)
                if any(r is None for r in results) and shared is not None and id(shared) in raw_shared:
                    try:
                        cur_shared[0] = client.scatter(raw_shared[id(shared)], broadcast=True, hash=False)
                    except Exception:
                        pass
                return results
            outputs, retries = gr_execute_with_retries(execute, tasks, task_retries)
            if len(outputs) < len(tasks):
                outputs = [None] * len(tasks)
            return steps.add(outputs, time.perf_counter() - start, len(tasks), retries)
        with active_dask_client(client, allow_kill=(n_workers >= 2)):
            monitor = gr_start_monitor()
            start = time.perf_counter()
            try:
                if algorithm == 'bfs':
                    stats, iters, conv, status = gr_drive_bfs(graph, step, chunk_size, model)
                elif algorithm == 'shortest_path':
                    stats, iters, conv, status = gr_drive_shortest_path(graph, step, chunk_size, model)
                elif algorithm == 'pagerank':
                    stats, iters, conv, status = gr_drive_pagerank(graph, step, publish, chunk_size, model)
                else:
                    stats, iters, conv, status = gr_drive_degree(graph, step, chunk_size, model)
            finally:
                elapsed = time.perf_counter() - start
                cpu, memory = gr_stop_monitor(monitor)
    finally:
        client.close()
        cluster.close()
    return gr_make_result(algorithm, 'dask', info, stats, iters, conv, steps, elapsed, startup, cpu, memory, n_workers, worker_ids, baseline_time, status)