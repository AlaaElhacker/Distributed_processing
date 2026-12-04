# DistributedProcessing — Parallel & Distributed Performance Studio

A Python desktop application (PySide6) for benchmarking, monitoring, and analyzing **Sequential**, **Multi-core (`multiprocessing`)**, and **Distributed (`dask.distributed`)** execution across **K-Means Clustering**, **Graph Processing**, and **Monte Carlo Portfolio Simulation**.

---

## Main Features

- **Three Execution Backends**: Compare single-process Sequential baselines against Python `multiprocessing` and Dask `LocalCluster` distributed execution.
- **Three Computational Workloads**: Custom NumPy-vectorized K-Means++ clustering, CSR Graph Analytics (BFS, Weighted Shortest Path, PageRank, Degree Centrality), and correlated multi-asset Monte Carlo simulation.
- **Scheduling & Load Balancing Comparison**: Compare `Static`, `Static + LPT` (Longest Processing Time first), and `Dynamic` scheduling using real per-worker task start/end timestamps.
- **Live Dask Fault Tolerance**: Terminate an active Dask worker mid-computation (manual **Kill One Worker** button or optional deterministic threshold injection), observe Dask task rescheduling, and automatically verify recovered results against the Sequential baseline.
- **Non-blocking Real-Time Monitor**: Live progress bar, persistent elapsed timer across screen navigation, CPU utilization, process-tree RAM telemetry charts, active worker counts, run timings, and live event log.
- **Comprehensive Results & Exports**: Four interactive Matplotlib charts, KPI summary cards, persistent experiment history (`results/jobs/`), CSV exports, and multi-page PDF performance reports.

---

## System Architecture

```text
GUI (PySide6) ──▶ Services ──▶ Backend
```

- **Backend (`backend/`)**: Pure Python, NumPy, `multiprocessing`, and `dask.distributed` computation, chunking, scheduling, and experiment execution. Contains zero Qt dependencies.
- **Services (`services/`)**: Background thread job orchestration (`ExperimentService`), `psutil` system resource sampling (`MonitoringService`), Matplotlib figure builders (`chart_services`), and CSV/PDF/history persistence (`ExportService`).
- **GUI (`gui/`)**: Dark-themed PySide6 desktop interface with three screens (`Configure & Run`, `Live Monitor`, `Results & Analysis`), polling `ExperimentService.snapshot()` via a `QTimer` so the UI never freezes.

---

## Supported Algorithms

### 1. K-Means Clustering (`backend/kmeans.py`)
- Custom K-Means++ initialization (`km_pick_initial_centers`) and vectorized chunked distance/centroid updates (no external ML library used for the core algorithm).
- Identical initial centroids across Sequential, Multi-core, and Distributed runs for fair comparison.
- Supports preset sizes (`10,000`, `100,000`, `1,000,000` points), custom synthetic sizes, external CSV/TXT datasets, configurable `k` and `max_iter`, and reports inertia and iterations.

### 2. Graph Processing (`backend/graph.py`)
- Compressed Sparse Row (`gr_Graph`) representation supporting four algorithms:
  - **Breadth-First Search (`bfs`)**
  - **Weighted Shortest Path (`shortest_path`)**
  - **PageRank (`pagerank`)**
  - **Degree Centrality (`degree_centrality`)**
- Handles iterative/level-synchronized dependencies (BFS frontiers, shortest-path rounds, PageRank vector broadcasts) and estimates parallel synchronization/communication residuals.
- Supports preset sizes (`10k n / 50k e`, `100k n / 500k e`, `1M n / 5M e`), custom synthetic graphs, and external edge-list files.

### 3. Monte Carlo Simulation (`backend/monte_carlo.py`)
- Correlated 4-asset Geometric Brownian Motion portfolio simulation (default 1-year horizon, 95% confidence level).
- Independent parallel RNG substreams generated via `np.random.SeedSequence.spawn`, seeded by a user-provided seed.
- Aggregates raw chunk returns (`np.concatenate`) before computing global statistics—never averaging chunk percentiles.
- Reports **mean return**, **probability of loss**, **Value at Risk (VaR)**, and **worst-case return** for up to `10,000,000` simulations.

---

## Execution Backends

| Backend | Implementation | Key Characteristics |
|---|---|---|
| **Sequential** | Single-process Python/NumPy | Zero pool/cluster startup; provides the baseline execution time $T_1$. |
| **Multi-core** | `multiprocessing.Pool` / `ProcessPoolExecutor` | Parallel chunk execution across local CPU cores; PageRank uses `multiprocessing.RawArray` shared memory. |
| **Distributed** | Dask `LocalCluster` + `Client` | Process-based distributed workers (`threads_per_worker=1`), data broadcasting (`broadcast=True`), task retries, and dynamic rescheduling. |

---

## Scheduling Strategies & Fault Tolerance

- **Worker Timeline (`backend/scheduler.py`)**: `MulticoreScheduler` and `DaskScheduler` record actual per-worker wall-clock task timestamps (`start`, `end`, `duration`, `worker_id`) to compare:
  - `Static (before)`: Contiguous pre-assigned task buckets.
  - `Static + LPT (after)`: Cost-sorted Longest Processing Time static balancing.
  - `Dynamic`: Shared work queue where free workers pull the next available task.
  - *(Note: `ExperimentConfig.strategy` and `balance` apply to `run_scheduled` / `run_timeline_comparison` for Chart 4; `run_experiment` executes the direct per-problem engines for Charts 1–3.)*
- **Dask Fault Tolerance**:
  - **Manual**: Click **Kill One Worker** on **Live Monitor** (enabled during active Distributed runs with $\ge 2$ killable workers) to terminate one Dask worker via `Client.run(os._exit, 1, ...)`.
  - **Optional Auto-Injection**: Disabled by default; configurable in **Configure & Run** to inject one worker failure at a chosen progress threshold.
  - **Recovery & Verification**: Dask detects the lost worker, restarts/reschedules unfinished tasks onto surviving workers (with broadcast data replicas for K-Means and Graph PageRank), logs events in **Live Monitor**, and verifies recovered outputs against the Sequential baseline.
  - **Limitation**: In strict static Dask scheduling (`allow_steal=False`), tasks are pinned to fixed worker socket addresses and cannot migrate if that pinned worker dies; **Kill One Worker** is disabled in that mode.

---

## Monitoring & Performance Metrics

- **Live Monitor**: Overall progress bar, current algorithm & mode, persistent elapsed timer (preserved across screen switches), active workers & live child processes, completed/failed task counts, most recent run execution time, live CPU % and process-tree RAM (MB) dual-panel chart, and event log.
- **Measured vs. Estimated Metrics**:
  - **Directly Measured**: Execution time ($T_1, T_n$), pool/cluster startup time, system CPU %, process-tree RSS memory (MB), and completed/failed task counts.
  - **Derived / Estimated**: Speedup ($S = T_1 / T_n$), Parallel Efficiency ($E = S / n$), and parallel/communication overhead estimate (`wall - sum(task_times)/workers` + scatter time for K-Means; `wall - sum(task_times)/workers` for Monte Carlo; synchronization residual `sum(max(wall - slowest_task, 0))` for Graph).

---

## Project Structure

```text
DistributedProcessing/
├── main.py                        # Desktop application entry point (multiprocessing freeze_support + Qt init)
├── requirements.txt               # Runtime dependencies only
├── requirements-dev.txt           # Runtime + testing/reference validation dependencies
├── Dockerfile                     # Container image for backend/GUI execution
├── docker-compose.yml             # Compose service with shared memory & X11 display configuration
├── .dockerignore
├── .gitignore
├── .env.example
├── LICENSE
├── CONTRIBUTING.md
├── backend/
│   ├── common.py                  # ExperimentConfig, ProgressTracker, presets, active Dask registry
│   ├── kmeans.py                  # K-Means++ sequential, multicore, and Dask implementations
│   ├── graph.py                   # CSR Graph BFS, Shortest Path, PageRank, Degree Centrality
│   ├── monte_carlo.py             # SeedSequence-based portfolio Monte Carlo engines
│   ├── scheduler.py               # MulticoreScheduler & DaskScheduler (Static, Static+LPT, Dynamic)
│   ├── experiment_runner.py       # Benchmark grid orchestration, speedup/summary, fault verification
│   └── legacy_notebook.py         # Original notebook reference archive
├── services/
│   ├── experiment_service.py      # Background worker execution, stop/kill orchestration, persistence
│   ├── monitoring_service.py      # psutil CPU & process-tree RAM sampler
│   ├── chart_services.py          # Four Matplotlib performance figures
│   └── export_service.py          # CSV exports, PDF reports, and results/jobs persistence
├── gui/
│   ├── main_window.py             # MainWindow, Sidebar + QStackedWidget navigation, QTimer polling
│   ├── styles/                    # Dark theme QSS & Matplotlib dark-mode adapter
│   ├── components/                # Sidebar, MetricCard, SafeFigureCanvas/ChartView, DataFrameTable
│   └── pages/                     # Configure & Run, Live Monitor, Results & Performance Analysis
├── data/                          # User/sample datasets directory
├── results/                       # Generated CSVs, PDF reports, and job history (ignored by git)
└── tests/                         # Backend, correctness, Dask fault-tolerance, and GUI integration tests
```

---

## Installation

### Native Setup (Windows, macOS, Linux)

Requires **Python 3.9+**.

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd DistributedProcessing

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell / CMD

# 3. Install runtime dependencies (or requirements-dev.txt for testing)
pip install -r requirements.txt
# pip install -r requirements-dev.txt
```

---

## Running the Application

```bash
python main.py
```

On macOS/Linux with the project's `.venv`:
```bash
.venv/bin/python main.py
```

---

## Running Tests

Install development dependencies (`pip install -r requirements-dev.txt`), then run:

```bash
# Full backend, scikit-learn/NetworkX validation, Dask fault tolerance, and GUI integration suite
python -m pytest -v

# Standalone K-Means test suite
python -m pytest tests/testkemeans.py -v
```

> **Note:** GUI integration tests set `QT_QPA_PLATFORM=offscreen` automatically. Dask `LocalCluster` tests require localhost TCP socket binding on `127.0.0.1`.

---

## Dataset Upload Instructions & Supported Formats

In **Screen 1 — Configure & Run**, select **Load Dataset File** (supported for K-Means and Graph Processing):

- **K-Means (`backend/kmeans.py: km_load_dataset`)**:
  - Comma-delimited numeric CSV/TXT file (`.csv`, `.txt`) with one data point per row and numeric columns (2D numeric array; single-column files are reshaped to `(N, 1)`).
  - Must contain finite numbers only (`NaN`/`Inf` are rejected), no text header row, and at least `k` rows.
  - Example:
    ```text
    1.25,3.40
    -0.80,2.10
    4.50,-1.20
    ```
- **Graph Processing (`backend/graph.py: gr_load_graph`)**:
  - Edge-list text/CSV file (`.txt`, `.csv`, `.tsv`, `.edges`), one edge per line: `source target [weight]`.
  - Delimiters supported: whitespace, comma (`,`), or semicolon (`;`). Lines starting with `#` or `%` and blank lines are skipped.
  - Node identifiers may be integers or strings; optional `weight` defaults to `1.0` and must be finite and non-negative. Do not include a column header row.
  - Example:
    ```text
    # source target weight
    0 1 2.0
    0 2 1.5
    1 2 1.0
    ```

---

## Docker Support

This is a **desktop GUI (PySide6 / Qt 6)** application, not a web app. A normal headless container cannot open native windows on your desktop without display forwarding.

### Build the Image

```bash
docker build -t distributed-processing .
```

### Headless Smoke / Backend Execution

```bash
docker run --rm --shm-size=1g -e QT_QPA_PLATFORM=offscreen distributed-processing \
  python -c "from main import create_application; app, win = create_application([], results_dir='/tmp/r'); print('OK', win.stack.count()); win.close()"
```

### Running the Desktop GUI with Display Forwarding

- **Linux (X11)**:
  ```bash
  xhost +local:docker
  docker compose up --build
  # Or directly:
  docker run --rm --shm-size=1g -e DISPLAY=$DISPLAY \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v "$(pwd)/data:/app/data" -v "$(pwd)/results:/app/results" \
    distributed-processing
  ```
- **macOS (XQuartz)**:
  Install XQuartz (`brew install --cask xquartz`), enable *"Allow connections from network clients"* in XQuartz Preferences → Security, run `xhost +localhost`, then launch with `-e DISPLAY=host.docker.internal:0` (GUI rendering over XQuartz may be slower than native macOS execution; native `.venv/bin/python main.py` is recommended on macOS).
- **Windows (WSLg / VcXsrv)**:
  On Windows 11 with WSLg inside WSL2, share `/mnt/wslg/.X11-unix` and `DISPLAY=:0`; with VcXsrv on Windows host, allow public/access-control clients and pass `-e DISPLAY=host.docker.internal:0.0`. Native Windows `.venv\Scripts\python.exe main.py` is recommended for best GUI responsiveness.

> **Important:** `docker-compose.yml` configures `shm_size: "1gb"` because Python `multiprocessing` (`RawArray` and worker pools) requires sufficient `/dev/shm` shared memory on Linux containers. Dask runs locally via `LocalCluster` inside the container, matching native behavior.

---

## Screenshots

- *Placeholder — Configure & Run Screen*: `docs/screenshots/screen1_configure.png`
- *Placeholder — Live Monitor & Fault Recovery*: `docs/screenshots/screen2_monitor.png`
- *Placeholder — Results & 4 Performance Charts*: `docs/screenshots/screen3_results.png`

---

## Team & Contributions

- **[Team Member 1]** — *[Role / Modules]*
- **[Team Member 2]** — *[Role / Modules]*
- **[Team Member 3]** — *[Role / Modules]*

See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines and [LICENSE](LICENSE) for licensing terms.
