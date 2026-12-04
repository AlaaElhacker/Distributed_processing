import os
import time
import math
import uuid
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from backend.kmeans import km_process_chunk
from backend.graph import gr_degree_chunk, gr_multi_bfs_chunk, gr_multi_shortest_path_chunk, gr_pagerank_chunk
from backend.monte_carlo import mc_process_chunk

try:
    from dask.distributed import Client, LocalCluster
    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False

_SHARED = {}

def _init_worker(shared):
    global _SHARED
    _SHARED = shared or {}

def _noop(_):
    time.sleep(0.2)
    return os.getpid()

def _worker_label():
    """'W<name>' inside a Dask worker, 'P<pid>' inside a Multi-core process."""
    try:
        from distributed import get_worker
        return f"W{get_worker().name}"
    except Exception:
        return f"P{os.getpid()}"

def _dispatch(algorithm, args, shared, batch_data):
    if algorithm == "kmeans":
        index, centers = args
        return km_process_chunk(shared["chunks"][index], centers)
    if algorithm == "monte_carlo":
        n, seed_state, params = args
        return mc_process_chunk(n, seed_state, params)
    graph = shared["graph"]
    if algorithm == "graph_degree":
        return gr_degree_chunk(graph, args, None)
    if algorithm == "graph_bfs":
        return gr_multi_bfs_chunk(graph, args, None)
    if algorithm == "graph_shortest_path":
        return gr_multi_shortest_path_chunk(graph, args, None)
    if algorithm == "graph_pagerank":
        return gr_pagerank_chunk(graph, args, batch_data)
    raise ValueError(f"Unknown algorithm: {algorithm}")

def sched_run_task(task_id, algorithm, base_time, attempt, fail_ids, args,
                   shared=None, batch_data=None):
    """Runs ONE task and returns its log record (+ its result)."""
    if shared is None:
        shared = _SHARED
    wall_start = time.time()
    t0 = time.perf_counter()
    try:
        if attempt == 1 and task_id in fail_ids:
            raise RuntimeError("injected failure (test)")
        result = _dispatch(algorithm, args, shared, batch_data)
        status, error = "completed", ""
    except Exception as exc:
        result, status, error = None, "failed", repr(exc)
    duration = time.perf_counter() - t0
    start = wall_start - base_time
    return {"task_id": task_id, "algorithm": algorithm, "attempt": attempt,
            "worker_id": _worker_label(), "start": start, "end": start + duration,
            "duration": duration, "status": status, "error": error, "result": result}

"""## 6.2  Static / Dynamic assignment + Load balancing

"""

def _assign_static(tasks, n_workers, balance):
    """Static plan: decided BEFORE execution. Returns one task list per worker."""
    buckets = [[] for _ in range(n_workers)]
    if balance:
        loads = [0.0] * n_workers
        for t in sorted(tasks, key=lambda t: -t["cost"]):
            i = loads.index(min(loads))
            buckets[i].append(t)
            loads[i] += t["cost"]
    else:
        per = math.ceil(len(tasks) / n_workers) or 1
        for idx, t in enumerate(tasks):
            buckets[min(idx // per, n_workers - 1)].append(t)
    return buckets

class _BaseScheduler:
    backend = "base"

    def __init__(self, n_workers=4, strategy="dynamic", balance=False,
                 shared=None, retries=1, fail_ids=()):
        if strategy not in ("static", "dynamic"):
            raise ValueError("strategy must be 'static' or 'dynamic'")
        if not isinstance(n_workers, int) or n_workers < 1:
            raise ValueError("n_workers must be a positive integer")
        if retries < 0:
            raise ValueError("retries cannot be negative")
        self.n_workers, self.strategy, self.balance = n_workers, strategy, bool(balance)
        self.shared, self.retries = shared, int(retries)
        self.fail_ids = frozenset(fail_ids)
        self.records, self.startup_time = [], 0.0
        self.base_time, self.elapsed = None, None


    def _plan(self, tasks):
        if self.strategy == "static":
            return _assign_static(tasks, self.n_workers, self.balance)
        ordered = sorted(tasks, key=lambda t: -t["cost"]) if self.balance else list(tasks)
        return [ordered]

    def _failure_record(self, task, attempt, error, worker="unknown"):
        now = time.time() - self.base_time
        return {"task_id": task["task_id"], "algorithm": task["algorithm"], "attempt": attempt,
                "worker_id": worker, "start": now, "end": now, "duration": 0.0,
                "status": "failed", "error": error, "result": None}

    def run_batch(self, tasks, batch_data=None):
        """Runs one parallel step. Returns results in the SAME order as `tasks`
        (None for a task that failed even after all retries)."""
        pending, done = list(tasks), {}
        for attempt in range(1, self.retries + 2):
            if not pending:
                break
            out = self._execute(pending, attempt, batch_data)
            still_failed = []
            for t in pending:
                rec = out[t["task_id"]]
                result = rec.pop("result")
                self.records.append(rec)
                if rec["status"] == "completed":
                    done[t["task_id"]] = result
                else:
                    still_failed.append(t)
            pending = still_failed
        return [done.get(t["task_id"]) for t in tasks]

    def timeline(self):
        return pd.DataFrame(self.records)

    def __enter__(self):
        raise NotImplementedError

"""## 6.3  Multi-core backend"""

class MulticoreScheduler(_BaseScheduler):
    backend = "multicore"

    def _start_pools(self):
        make = lambda n: ProcessPoolExecutor(max_workers=n, initializer=_init_worker,
                                             initargs=(self.shared,))
        if self.strategy == "static":      # one process per pool => a task can only run where it was assigned
            self.pools = [make(1) for _ in range(self.n_workers)]
        else:                              # one shared pool => free worker takes the next task
            self.pools = [make(self.n_workers)]
        warm = [p.submit(_noop, 0) for p in self.pools for _ in range(1 if self.strategy == "static" else self.n_workers)]
        for f in warm:
            f.result()

    def __enter__(self):
        t0 = time.perf_counter()
        self._labels = {}
        self._start_pools()
        self.startup_time = time.perf_counter() - t0
        self.base_time = time.time()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.time() - self.base_time
        for p in self.pools:
            p.shutdown(wait=True, cancel_futures=True)
        return False

    def _label(self, pid_label):
        return self._labels.setdefault(pid_label, f"W{len(self._labels)}")

    def _execute(self, tasks, attempt, batch_data):
        plan, fut_map = self._plan(tasks), {}
        for i, bucket in enumerate(plan):
            pool = self.pools[i] if self.strategy == "static" else self.pools[0]
            label = f"W{i}" if self.strategy == "static" else None
            for t in bucket:
                fut = pool.submit(sched_run_task, t["task_id"], t["algorithm"], self.base_time,
                                  attempt, self.fail_ids, t["args"], None, batch_data)
                fut_map[fut] = (t, label)
        out, broken = {}, False
        for fut in as_completed(fut_map):
            t, label = fut_map[fut]
            try:
                rec = fut.result()
                rec["worker_id"] = label or self._label(rec["worker_id"])
            except Exception as exc:                       # e.g. the worker process was killed
                broken |= isinstance(exc, BrokenProcessPool)
                rec = self._failure_record(t, attempt, repr(exc), label or "unknown")
            out[t["task_id"]] = rec
        if broken:                                         # recover: rebuild the dead pool(s)
            for p in self.pools:
                p.shutdown(wait=False, cancel_futures=True)
            self._start_pools()
        return out

"""# 6.4  Dask backend"""

def _name_key(item):
    name = str(item[1].get("name"))
    return (0, int(name)) if name.isdigit() else (1, name)

class DaskScheduler(_BaseScheduler):
    """Same interface as MulticoreScheduler, executed on Dask workers.
    Pass `client=` to reuse an existing cluster (e.g. for the fault-tolerance demo)."""
    backend = "dask"

    def __init__(self, *args, client=None, allow_steal=False, **kwargs):
        super().__init__(*args, **kwargs)
        self._client, self._own_cluster = client, client is None
        self.allow_steal = allow_steal
        self._counter = 0

    def __enter__(self):
        t0 = time.perf_counter()
        if self._client is None:
            self._cluster = LocalCluster(n_workers=self.n_workers, threads_per_worker=1,
                                         processes=True, dashboard_address=None)
            self._client = Client(self._cluster)
        self.client = self._client
        from backend.common import register_active_dask_client, unregister_active_dask_client
        try:
            self.client.wait_for_workers(self.n_workers)
            info = self.client.scheduler_info()["workers"]
            self.workers = [addr for addr, _ in sorted(info.items(), key=_name_key)][:self.n_workers]

            self.shared_f = (self.client.scatter([self.shared], broadcast=True, hash=False)[0]
                             if self.shared else None)
            self.client.run(lambda: 0)                          # warm-up
            register_active_dask_client(
                self.client,
                allow_kill=(self.n_workers >= 2 and (self.strategy == "dynamic" or self.allow_steal)),
            )
        except Exception:
            unregister_active_dask_client(self.client)
            if self._own_cluster:
                self._client.close()
                self._cluster.close()
            raise
        self.startup_time = time.perf_counter() - t0
        self.base_time = time.time()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.time() - self.base_time
        from backend.common import unregister_active_dask_client
        unregister_active_dask_client(self.client)
        if self._own_cluster:
            self.client.close()
            self._cluster.close()
        return False

    def _execute(self, tasks, attempt, batch_data):
        from dask.distributed import as_completed as dask_completed
        plan = self._plan(tasks)
        bd = (self.client.scatter([batch_data], broadcast=True, hash=False)[0]
              if batch_data is not None else None)
        futures, info = [], {}
        for i, bucket in enumerate(plan):
            for t in bucket:
                self._counter += 1
                kw = {}
                if self.strategy == "static":
                    kw = dict(workers=[self.workers[i]], allow_other_workers=self.allow_steal)
                fut = self.client.submit(
                    sched_run_task, t["task_id"], t["algorithm"], self.base_time, attempt,
                    self.fail_ids, t["args"], self.shared_f, bd,
                    pure=False, key=f"{t['task_id']}-a{attempt}-{self._counter}", **kw)
                futures.append(fut)
                info[fut.key] = t
        out = {}
        for fut in dask_completed(futures):
            t = info[fut.key]
            try:
                rec = fut.result()
            except Exception as exc:
                rec = self._failure_record(t, attempt, repr(exc))
            out[t["task_id"]] = rec
        return out

def make_scheduler(backend, **kwargs):
    if backend == "multicore":
        return MulticoreScheduler(**kwargs)
    if backend == "dask":
        if not DASK_AVAILABLE:
            raise RuntimeError("Dask is not installed")
        return DaskScheduler(**kwargs)
    raise ValueError("backend must be 'multicore' or 'dask'")

"""# 6.5  Worker time, imbalance, timeline chart, comparison"""

def worker_report(timeline, n_workers, makespan):
    """Per-worker busy time / idle time / utilization + run summary."""
    done = timeline[timeline["status"] == "completed"]
    per_worker = (done.groupby("worker_id")
                      .agg(tasks=("task_id", "count"), busy_time=("duration", "sum"),
                           first_start=("start", "min"), last_end=("end", "max")))
    expected = [f"W{i}" for i in range(n_workers)]
    per_worker = per_worker.reindex(sorted(set(expected) | set(per_worker.index)))
    per_worker[["tasks", "busy_time"]] = per_worker[["tasks", "busy_time"]].fillna(0)
    per_worker["utilization"] = per_worker["busy_time"] / makespan
    per_worker["idle_time"] = makespan - per_worker["busy_time"]
    mean_busy = per_worker["busy_time"].mean()
    ids_all = set(timeline["task_id"])
    ids_ok = set(done["task_id"])
    summary = {
        "makespan_s": float(makespan),
        "imbalance_ratio": float(per_worker["busy_time"].max() / mean_busy) if mean_busy > 0 else 1.0,
        "avg_utilization": float(per_worker["utilization"].mean()),
        "max_idle_s": float(per_worker["idle_time"].max()),
        "tasks": len(ids_all),
        "completed": len(ids_ok),
        "failed_attempts": int((timeline["status"] == "failed").sum()),
        "permanently_failed": len(ids_all - ids_ok),
    }
    return per_worker, summary

def _package(s, result):
    tl = s.timeline()
    per_worker, summary = worker_report(tl, s.n_workers, s.elapsed)
    summary.update(backend=s.backend, strategy=s.strategy, balanced=s.balance,
                   startup_s=float(s.startup_time))
    return {"result": result, "timeline": tl, "per_worker": per_worker, "summary": summary}

def _require_all(results, tasks):
    missing = [t["task_id"] for t, r in zip(tasks, results) if r is None]
    if missing:
        raise RuntimeError(f"{len(missing)} task(s) failed after all retries: {missing[:5]}")

def plot_worker_timeline(run_or_timeline, title="Worker Timeline", n_workers=None, ax=None, show_ids=None):
    is_run = isinstance(run_or_timeline, dict)
    tl = run_or_timeline["timeline"] if is_run else run_or_timeline
    if n_workers is None and is_run:
        n_workers = len(run_or_timeline["per_worker"])
    workers = sorted(set(tl["worker_id"]) | {f"W{i}" for i in range(n_workers or 0)})
    row = {w: i for i, w in enumerate(workers)}
    own_fig = ax is None
    if own_fig:
        _, ax = plt.subplots(figsize=(12, 0.6 * len(workers) + 2))
    show_ids = (len(tl) <= 40) if show_ids is None else show_ids
    for _, r in tl.iterrows():
        ok = r["status"] == "completed"
        ax.broken_barh([(r["start"], max(r["duration"], 1e-6))], (row[r["worker_id"]] - 0.4, 0.8),
                       facecolors="tab:blue" if ok else "tab:red", edgecolor="white", linewidth=0.4,
                       alpha=0.9 if ok else 0.8)
        if show_ids and ok:
            ax.text(r["start"] + r["duration"] / 2, row[r["worker_id"]], str(r["task_id"]),
                    ha="center", va="center", fontsize=6, color="white")
    ax.set_yticks(range(len(workers)))
    ax.set_yticklabels(workers)
    ax.invert_yaxis()
    ax.set_xlabel("Time since start (s)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    if own_fig:
        plt.tight_layout()
        plt.show()

def plot_timelines(runs, cols=1):
    """Several timelines on the same time axis (for before/after comparison)."""
    xmax = max(r["timeline"]["end"].max() for r in runs.values())
    n = len(runs)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12 * cols, 2.6 * rows + 0.6), squeeze=False)
    for ax, (name, r) in zip(axes.ravel(), runs.items()):
        s = r["summary"]
        plot_worker_timeline(r, f"{name}  |  makespan {s['makespan_s']:.3f}s, "
                                f"imbalance {s['imbalance_ratio']:.2f}, utilization {s['avg_utilization']:.0%}",
                             n_workers=len(r["per_worker"]), ax=ax, show_ids=False)
        ax.set_xlim(0, xmax * 1.02)
    plt.tight_layout()
    plt.show()

def compare_scheduling(runs):
    rows = [{"run": name, **{k: r["summary"][k] for k in
             ("backend", "strategy", "balanced", "makespan_s", "imbalance_ratio", "avg_utilization",
              "max_idle_s", "tasks", "completed", "failed_attempts", "permanently_failed")}}
            for name, r in runs.items()]
    return pd.DataFrame(rows)

def export_scheduling_csv(runs, prefix="results/scheduling"):
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    compare_scheduling(runs).to_csv(f"{prefix}_summary.csv", index=False)
    pd.concat([r["timeline"].assign(run=name) for name, r in runs.items()]).to_csv(f"{prefix}_timeline.csv", index=False)
    pd.concat([r["per_worker"].assign(run=name) for name, r in runs.items()]).to_csv(f"{prefix}_workers.csv")
    return f"{prefix}_summary.csv", f"{prefix}_timeline.csv", f"{prefix}_workers.csv"
