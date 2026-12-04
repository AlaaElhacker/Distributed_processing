"""Screen 1: Configure & Run — experiment setup, dataset selection, validation, and launch."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from backend.common import (
    DASK_AVAILABLE,
    EXPERIMENT_KINDS,
    GRAPH_ALGORITHMS,
    PRESETS,
    PROBLEM_TITLES,
    PROBLEMS,
    ExperimentConfig,
    size_label,
)
from backend.graph import gr_load_graph
from backend.kmeans import km_load_dataset, km_validate_dataset
from backend.monte_carlo import mc_DEFAULT_PARAMS
from gui.components.chart_widget import page_header
from backend.experiment_runner import build_grids


class ConfigurePage(QWidget):
    """Experiment configuration screen."""

    start_requested = Signal(object, bool)      # (ExperimentConfig, run_timeline_after)
    timeline_requested = Signal(object, str)    # (ExperimentConfig, backend)
    stop_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Page")
        self._loaded_size = None
        self._build_ui()
        self._on_problem_changed()
        self._update_estimate()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)

        container = QWidget()
        container.setObjectName("Page")
        scroll.setWidget(container)

        root = QVBoxLayout(container)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        root.addWidget(
            page_header(
                "Configure & Run Experiment",
                "Select a computational workload, configure dataset and parallel execution parameters, and launch benchmarks.",
            )
        )

        # Validation error banner (hidden unless validation fails)
        self._error_banner = QFrame()
        self._error_banner.setStyleSheet(
            "background-color: #2b1215; border: 1px solid #ef4444; border-radius: 8px; padding: 8px;"
        )
        eb_lay = QHBoxLayout(self._error_banner)
        eb_lay.setContentsMargins(12, 8, 12, 8)
        self._error_label = QLabel()
        self._error_label.setStyleSheet("color: #fecaca; font-weight: 500;")
        self._error_label.setWordWrap(True)
        eb_lay.addWidget(self._error_label)
        self._error_banner.hide()
        root.addWidget(self._error_banner)

        # Two-column responsive grid for configuration groups
        columns = QGridLayout()
        columns.setHorizontalSpacing(18)
        columns.setVerticalSpacing(14)
        columns.setColumnStretch(0, 1)
        columns.setColumnStretch(1, 1)

        # ---- Left Column: Algorithm, Dataset, Algorithm-Specific Params ----
        left_col = QVBoxLayout()
        left_col.setSpacing(14)

        left_col.addWidget(self._build_algorithm_group())
        left_col.addWidget(self._build_dataset_group())
        left_col.addWidget(self._build_algo_params_group())
        left_col.addStretch(1)

        # ---- Right Column: Execution Modes, Parallel Params, Benchmark Suites ----
        right_col = QVBoxLayout()
        right_col.setSpacing(14)

        right_col.addWidget(self._build_execution_group())
        right_col.addWidget(self._build_benchmark_group())
        right_col.addStretch(1)

        columns.addLayout(left_col, 0, 0)
        columns.addLayout(right_col, 0, 1)
        root.addLayout(columns)

        # ---- Bottom Action Bar ----
        action_card = QFrame()
        action_card.setObjectName("Card")
        act_lay = QHBoxLayout(action_card)
        act_lay.setContentsMargins(18, 14, 18, 14)
        act_lay.setSpacing(12)

        self._estimate_label = QLabel("Estimated runs: -")
        self._estimate_label.setObjectName("Muted")
        act_lay.addWidget(self._estimate_label, 1)

        self._btn_timeline = QPushButton("Run Timeline Comparison")
        self._btn_timeline.setProperty("role", "accent")
        self._btn_timeline.setToolTip("Run Static, Static+LPT, and Dynamic scheduling comparison (Chart 4)")
        self._btn_timeline.clicked.connect(self._on_run_timeline)

        self._btn_stop = QPushButton("Stop")
        self._btn_stop.setProperty("role", "danger")
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self.stop_requested.emit)

        self._btn_start = QPushButton("Start Experiment")
        self._btn_start.setProperty("role", "primary")
        self._btn_start.clicked.connect(self._on_start)

        act_lay.addWidget(self._btn_timeline)
        act_lay.addWidget(self._btn_stop)
        act_lay.addWidget(self._btn_start)
        root.addWidget(action_card)

    # ------------------------------------------------------------------
    # Group builders
    # ------------------------------------------------------------------
    def _build_algorithm_group(self) -> QGroupBox:
        box = QGroupBox("1. Algorithm Selection")
        lay = QVBoxLayout(box)
        lay.setSpacing(8)

        self._algo_combo = QComboBox()
        for p in PROBLEMS:
            self._algo_combo.addItem(PROBLEM_TITLES[p], p)
        self._algo_combo.currentIndexChanged.connect(self._on_problem_changed)

        self._algo_desc = QLabel()
        self._algo_desc.setObjectName("Muted")
        self._algo_desc.setWordWrap(True)

        lay.addWidget(self._algo_combo)
        lay.addWidget(self._algo_desc)
        return box

    def _build_dataset_group(self) -> QGroupBox:
        box = QGroupBox("2. Dataset Source & Size")
        lay = QVBoxLayout(box)
        lay.setSpacing(10)

        # Radio: Preset synthetic / Custom synthetic / Load file
        src_row = QHBoxLayout()
        self._src_group = QButtonGroup(self)
        self._rb_preset = QRadioButton("Synthetic Preset")
        self._rb_custom = QRadioButton("Custom Synthetic")
        self._rb_file = QRadioButton("Load Dataset File")
        self._rb_preset.setChecked(True)
        for rb in (self._rb_preset, self._rb_custom, self._rb_file):
            self._src_group.addButton(rb)
            src_row.addWidget(rb)
            rb.toggled.connect(self._update_dataset_ui)
        src_row.addStretch(1)
        lay.addLayout(src_row)

        # Stacked widgets for the 3 dataset modes
        self._ds_stack = QStackedWidget()

        # Page 0: Preset dropdown
        w_preset = QWidget()
        p_lay = QFormLayout(w_preset)
        p_lay.setContentsMargins(0, 4, 0, 0)
        self._size_combo = QComboBox()
        self._size_combo.currentIndexChanged.connect(self._update_estimate)
        p_lay.addRow("Dataset size:", self._size_combo)
        self._ds_stack.addWidget(w_preset)

        # Page 1: Custom synthetic inputs
        w_custom = QWidget()
        c_lay = QFormLayout(w_custom)
        c_lay.setContentsMargins(0, 4, 0, 0)
        self._custom_n_spin = QSpinBox()
        self._custom_n_spin.setRange(10, 20_000_000)
        self._custom_n_spin.setSingleStep(1000)
        self._custom_n_spin.setValue(10_000)
        self._custom_n_label = QLabel("Points / Simulations:")
        c_lay.addRow(self._custom_n_label, self._custom_n_spin)

        self._custom_edges_label = QLabel("Edges:")
        self._custom_edges_spin = QSpinBox()
        self._custom_edges_spin.setRange(0, 50_000_000)
        self._custom_edges_spin.setSingleStep(5000)
        self._custom_edges_spin.setValue(50_000)
        c_lay.addRow(self._custom_edges_label, self._custom_edges_spin)
        self._ds_stack.addWidget(w_custom)

        # Page 2: File picker
        w_file = QWidget()
        f_lay = QVBoxLayout(w_file)
        f_lay.setContentsMargins(0, 4, 0, 0)
        f_lay.setSpacing(6)
        file_row = QHBoxLayout()
        self._file_edit = QLineEdit()
        self._file_edit.setPlaceholderText("Select a CSV/TXT numeric dataset or edge list...")
        self._file_edit.textChanged.connect(self._on_file_text_changed)
        btn_browse = QPushButton("Browse...")
        btn_browse.clicked.connect(self._browse_dataset)
        file_row.addWidget(self._file_edit, 1)
        file_row.addWidget(btn_browse)
        f_lay.addLayout(file_row)

        self._file_info = QLabel("No file selected.")
        self._file_info.setObjectName("Muted")
        self._file_info.setWordWrap(True)
        f_lay.addWidget(self._file_info)
        self._ds_stack.addWidget(w_file)

        lay.addWidget(self._ds_stack)
        return box

    def _build_algo_params_group(self) -> QGroupBox:
        box = QGroupBox("3. Algorithm-Specific Parameters")
        lay = QVBoxLayout(box)

        self._param_stack = QStackedWidget()

        # Page 0: K-Means parameters
        w_km = QWidget()
        km_form = QFormLayout(w_km)
        km_form.setContentsMargins(0, 2, 0, 2)
        km_form.setSpacing(10)
        self._km_k_spin = QSpinBox()
        self._km_k_spin.setRange(1, 500)
        self._km_k_spin.setValue(5)
        self._km_iter_spin = QSpinBox()
        self._km_iter_spin.setRange(1, 2000)
        self._km_iter_spin.setValue(100)
        km_form.addRow("Clusters (k):", self._km_k_spin)
        km_form.addRow("Max iterations:", self._km_iter_spin)
        self._param_stack.addWidget(w_km)

        # Page 1: Graph parameters
        w_gr = QWidget()
        gr_form = QFormLayout(w_gr)
        gr_form.setContentsMargins(0, 2, 0, 2)
        gr_form.setSpacing(10)
        self._gr_algo_combo = QComboBox()
        gr_labels = {
            "bfs": "Breadth-First Search (BFS)",
            "shortest_path": "Shortest Path (Weighted)",
            "pagerank": "PageRank",
            "degree_centrality": "Degree Centrality",
        }
        for a in GRAPH_ALGORITHMS:
            self._gr_algo_combo.addItem(gr_labels.get(a, a), a)
        self._gr_algo_combo.setCurrentIndex(GRAPH_ALGORITHMS.index("pagerank"))
        self._gr_algo_combo.currentIndexChanged.connect(self._on_graph_algo_changed)

        self._gr_iter_label = QLabel("Max iterations (PageRank):")
        self._gr_iter_spin = QSpinBox()
        self._gr_iter_spin.setRange(1, 2000)
        self._gr_iter_spin.setValue(100)

        gr_form.addRow("Graph algorithm:", self._gr_algo_combo)
        gr_form.addRow(self._gr_iter_label, self._gr_iter_spin)
        self._param_stack.addWidget(w_gr)

        # Page 2: Monte Carlo parameters summary
        w_mc = QWidget()
        mc_lay = QVBoxLayout(w_mc)
        mc_lay.setContentsMargins(0, 2, 0, 2)
        mc_info = QLabel(
            f"Portfolio Model: {len(mc_DEFAULT_PARAMS['weights'])} correlated assets "
            f"(GBM)\n"
            f"Initial Value: ${mc_DEFAULT_PARAMS['initial_value']:,.0f}  |  "
            f"Horizon: {mc_DEFAULT_PARAMS['horizon_years']:.1f} yr\n"
            f"VaR Confidence: {mc_DEFAULT_PARAMS['confidence_level']:.0%}  |  "
            f"Tail Fraction: {mc_DEFAULT_PARAMS['worst_fraction']:.1%}"
        )
        mc_info.setObjectName("Muted")
        mc_info.setWordWrap(True)
        mc_lay.addWidget(mc_info)
        self._param_stack.addWidget(w_mc)

        lay.addWidget(self._param_stack)
        return box

    def _build_execution_group(self) -> QGroupBox:
        box = QGroupBox("4. Execution & Scheduling Configuration")
        form = QFormLayout(box)
        form.setSpacing(10)

        # Execution Modes
        modes_box = QWidget()
        m_lay = QHBoxLayout(modes_box)
        m_lay.setContentsMargins(0, 0, 0, 0)
        m_lay.setSpacing(14)
        self._chk_seq = QCheckBox("Sequential")
        self._chk_multi = QCheckBox("Multi-core")
        self._chk_dask = QCheckBox("Distributed (Dask)")
        self._chk_seq.setChecked(True)
        self._chk_multi.setChecked(True)
        self._chk_dask.setChecked(DASK_AVAILABLE)
        if not DASK_AVAILABLE:
            self._chk_dask.setEnabled(False)
            self._chk_dask.setToolTip("Dask distributed is not installed in this environment.")
        for chk in (self._chk_seq, self._chk_multi, self._chk_dask):
            chk.toggled.connect(self._update_estimate)
            m_lay.addWidget(chk)
        m_lay.addStretch(1)
        form.addRow("Execution modes:", modes_box)

        # Workers
        self._workers_spin = QSpinBox()
        max_w = max(16, (os.cpu_count() or 4) * 2)
        self._workers_spin.setRange(1, max_w)
        self._workers_spin.setValue(min(os.cpu_count() or 1, 4))
        self._workers_spin.valueChanged.connect(self._update_estimate)
        form.addRow("Number of workers:", self._workers_spin)

        # Chunk size
        chunk_row = QWidget()
        ch_lay = QHBoxLayout(chunk_row)
        ch_lay.setContentsMargins(0, 0, 0, 0)
        ch_lay.setSpacing(8)
        self._chunk_preset_combo = QComboBox()
        self._chunk_preset_combo.currentIndexChanged.connect(self._on_chunk_preset_selected)
        self._chunk_spin = QSpinBox()
        self._chunk_spin.setRange(1, 10_000_000)
        self._chunk_spin.setSingleStep(500)
        self._chunk_spin.setValue(10_000)
        ch_lay.addWidget(self._chunk_preset_combo, 1)
        ch_lay.addWidget(self._chunk_spin, 1)
        form.addRow("Chunk size:", chunk_row)

        # Scheduling strategy + LPT balance
        sched_row = QWidget()
        sc_lay = QHBoxLayout(sched_row)
        sc_lay.setContentsMargins(0, 0, 0, 0)
        sc_lay.setSpacing(12)
        self._strategy_combo = QComboBox()
        self._strategy_combo.addItem("Dynamic", "dynamic")
        self._strategy_combo.addItem("Static", "static")
        self._balance_chk = QCheckBox("LPT Load Balancing")
        self._balance_chk.setToolTip("Sort tasks by descending cost (Longest Processing Time first)")
        sc_lay.addWidget(self._strategy_combo, 1)
        sc_lay.addWidget(self._balance_chk)
        form.addRow("Scheduling strategy:", sched_row)

        # Repetitions & Seed
        rep_seed = QWidget()
        rs_lay = QHBoxLayout(rep_seed)
        rs_lay.setContentsMargins(0, 0, 0, 0)
        rs_lay.setSpacing(12)
        self._reps_spin = QSpinBox()
        self._reps_spin.setRange(1, 20)
        self._reps_spin.setValue(2)
        self._reps_spin.valueChanged.connect(self._update_estimate)
        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(0, 999_999)
        self._seed_spin.setValue(42)
        rs_lay.addWidget(self._reps_spin, 1)
        rs_lay.addWidget(QLabel("Random seed:"))
        rs_lay.addWidget(self._seed_spin, 1)
        form.addRow("Repetitions:", rep_seed)

        # Optional deterministic Dask fault injection (disabled by default)
        fault_row = QWidget()
        ft_lay = QHBoxLayout(fault_row)
        ft_lay.setContentsMargins(0, 0, 0, 0)
        ft_lay.setSpacing(8)
        self._chk_inject_fault = QCheckBox("Auto-inject 1 Dask worker failure at")
        self._chk_inject_fault.setChecked(False)
        self._chk_inject_fault.setToolTip(
            "Disabled by default. When enabled with Distributed (Dask) and 2+ workers, "
            "terminates one Dask worker once at the specified progress threshold."
        )
        self._fault_pct_spin = QSpinBox()
        self._fault_pct_spin.setRange(1, 99)
        self._fault_pct_spin.setValue(50)
        self._fault_pct_spin.setSuffix("%")
        self._fault_pct_spin.setEnabled(False)
        self._chk_inject_fault.toggled.connect(self._fault_pct_spin.setEnabled)
        self._chk_dask.toggled.connect(self._sync_fault_controls)
        self._workers_spin.valueChanged.connect(self._sync_fault_controls)
        ft_lay.addWidget(self._chk_inject_fault)
        ft_lay.addWidget(self._fault_pct_spin)
        ft_lay.addStretch(1)
        form.addRow("Fault tolerance:", fault_row)
        self._sync_fault_controls()

        return box

    def _build_benchmark_group(self) -> QGroupBox:
        box = QGroupBox("5. Benchmark Suites (Charts 1–4)")
        lay = QVBoxLayout(box)
        lay.setSpacing(8)

        note = QLabel(
            "Select which benchmark sweeps to execute. Sequential baseline is run automatically when speedup is computed."
        )
        note.setObjectName("Muted")
        note.setWordWrap(True)
        lay.addWidget(note)

        grid = QGridLayout()
        self._chk_exp_modes = QCheckBox("Mode comparison (Chart 1)")
        self._chk_exp_modes.setChecked(True)
        self._chk_exp_workers = QCheckBox("Worker scaling (Chart 2)")
        self._chk_exp_workers.setChecked(True)
        self._chk_exp_chunks = QCheckBox("Chunk size analysis (Chart 3)")
        self._chk_exp_chunks.setChecked(True)
        self._chk_exp_all_sizes = QCheckBox("Sweep all preset dataset sizes")
        self._chk_run_timeline = QCheckBox("Also run Worker Timeline comparison (Chart 4)")
        self._chk_run_timeline.setChecked(True)

        for chk in (
            self._chk_exp_modes,
            self._chk_exp_workers,
            self._chk_exp_chunks,
            self._chk_exp_all_sizes,
            self._chk_run_timeline,
        ):
            chk.toggled.connect(self._update_estimate)

        grid.addWidget(self._chk_exp_modes, 0, 0)
        grid.addWidget(self._chk_exp_workers, 0, 1)
        grid.addWidget(self._chk_exp_chunks, 1, 0)
        grid.addWidget(self._chk_exp_all_sizes, 1, 1)
        grid.addWidget(self._chk_run_timeline, 2, 0, 1, 2)
        lay.addLayout(grid)

        form = QFormLayout()
        form.setContentsMargins(0, 4, 0, 0)
        self._worker_list_edit = QLineEdit("1, 2, 4")
        self._worker_list_edit.setPlaceholderText("e.g. 1, 2, 4")
        self._worker_list_edit.textChanged.connect(self._update_estimate)
        self._chunk_list_edit = QLineEdit()
        self._chunk_list_edit.setPlaceholderText("Leave blank for problem presets")
        self._chunk_list_edit.textChanged.connect(self._update_estimate)
        form.addRow("Worker scaling list:", self._worker_list_edit)
        form.addRow("Chunk scaling list:", self._chunk_list_edit)
        lay.addLayout(form)

        return box

    # ------------------------------------------------------------------
    # Dynamic UI updates
    # ------------------------------------------------------------------
    def _current_problem(self) -> str:
        return self._algo_combo.currentData()

    def _on_problem_changed(self) -> None:
        prob = self._current_problem()
        preset = PRESETS[prob]

        descriptions = {
            "kmeans": "Iterative K-Means++ clustering over 2D/ND numeric arrays (CSV/TXT or synthetic Gaussian blobs).",
            "graph": "CSR graph analytics supporting BFS, Weighted Shortest Path, PageRank, and Degree Centrality.",
            "monte_carlo": "Correlated multi-asset Geometric Brownian Motion portfolio risk & Value-at-Risk (VaR) simulation.",
        }
        self._algo_desc.setText(descriptions[prob])

        # Dataset sizes dropdown
        self._size_combo.blockSignals(True)
        self._size_combo.clear()
        for s in preset["sizes"]:
            self._size_combo.addItem(size_label(s), s)
        self._size_combo.blockSignals(False)

        # Custom synthetic fields
        if prob == "graph":
            self._custom_n_label.setText("Nodes:")
            self._custom_n_spin.setValue(10_000)
            self._custom_edges_label.setVisible(True)
            self._custom_edges_spin.setVisible(True)
            self._custom_edges_spin.setValue(50_000)
        elif prob == "monte_carlo":
            self._custom_n_label.setText("Simulations:")
            self._custom_n_spin.setValue(100_000)
            self._custom_edges_label.setVisible(False)
            self._custom_edges_spin.setVisible(False)
        else:
            self._custom_n_label.setText("Data points:")
            self._custom_n_spin.setValue(10_000)
            self._custom_edges_label.setVisible(False)
            self._custom_edges_spin.setVisible(False)

        # File loading only applies to kmeans and graph
        file_supported = prob in ("kmeans", "graph")
        self._rb_file.setEnabled(file_supported)
        if not file_supported and self._rb_file.isChecked():
            self._rb_preset.setChecked(True)
        if file_supported:
            self._file_edit.clear()
            self._file_info.setText("No file selected.")
            self._loaded_size = None

        # Algorithm-specific parameters page
        self._param_stack.setCurrentIndex(PROBLEMS.index(prob))
        if prob == "graph":
            self._on_graph_algo_changed()

        # Chunk presets
        self._chunk_preset_combo.blockSignals(True)
        self._chunk_preset_combo.clear()
        for c in preset["chunks"]:
            self._chunk_preset_combo.addItem(f"{c:,}", c)
        idx = self._chunk_preset_combo.findData(preset["default_chunk"])
        if idx >= 0:
            self._chunk_preset_combo.setCurrentIndex(idx)
        self._chunk_preset_combo.blockSignals(False)
        self._chunk_spin.setValue(preset["default_chunk"])
        self._chunk_list_edit.setPlaceholderText(", ".join(str(c) for c in preset["chunks"]))

        self._update_dataset_ui()
        self._update_estimate()

    def _on_graph_algo_changed(self) -> None:
        is_pr = self._gr_algo_combo.currentData() == "pagerank"
        self._gr_iter_label.setVisible(is_pr)
        self._gr_iter_spin.setVisible(is_pr)

    def _sync_fault_controls(self) -> None:
        can_fault = DASK_AVAILABLE and self._chk_dask.isChecked() and self._workers_spin.value() >= 2
        self._chk_inject_fault.setEnabled(can_fault)
        if not can_fault:
            self._chk_inject_fault.setChecked(False)
        self._fault_pct_spin.setEnabled(can_fault and self._chk_inject_fault.isChecked())

    def _on_chunk_preset_selected(self) -> None:
        val = self._chunk_preset_combo.currentData()
        if val is not None:
            self._chunk_spin.setValue(int(val))

    def _update_dataset_ui(self) -> None:
        if self._rb_preset.isChecked():
            self._ds_stack.setCurrentIndex(0)
        elif self._rb_custom.isChecked():
            self._ds_stack.setCurrentIndex(1)
        else:
            self._ds_stack.setCurrentIndex(2)
        self._chk_exp_all_sizes.setEnabled(self._rb_preset.isChecked())
        if not self._rb_preset.isChecked():
            self._chk_exp_all_sizes.setChecked(False)
        self._update_estimate()

    def _on_file_text_changed(self) -> None:
        self._loaded_size = None

    def _browse_dataset(self) -> None:
        prob = self._current_problem()
        filt = "Data files (*.csv *.txt *.tsv *.edges);;All files (*)"
        path, _ = QFileDialog.getOpenFileName(self, f"Select {PROBLEM_TITLES[prob]} Dataset", "", filt)
        if not path:
            return
        self._file_edit.setText(path)
        self._inspect_dataset_file(path)

    def _inspect_dataset_file(self, path: str) -> bool:
        prob = self._current_problem()
        try:
            if prob == "kmeans":
                arr = km_load_dataset(path)
                self._loaded_size = int(arr.shape[0])
                self._file_info.setText(
                    f"Loaded OK: {arr.shape[0]:,} points x {arr.shape[1]} features"
                )
            elif prob == "graph":
                g = gr_load_graph(path)
                self._loaded_size = (int(g.n), int(g.n_edges))
                self._file_info.setText(
                    f"Loaded OK: {g.n:,} nodes, {g.n_edges:,} edges"
                )
            return True
        except Exception as exc:
            self._loaded_size = None
            self._file_info.setText(f"Invalid dataset file: {exc}")
            return False

    # ------------------------------------------------------------------
    # Config construction & validation
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_int_list(text: str, name: str) -> tuple[int, ...]:
        raw = text.strip()
        if not raw:
            return ()
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        vals = []
        for p in parts:
            try:
                v = int(p)
            except ValueError:
                raise ValueError(f"{name} must be comma-separated integers (got '{p}')")
            if v < 1:
                raise ValueError(f"All values in {name} must be >= 1")
            vals.append(v)
        return tuple(vals)

    def build_config(self) -> ExperimentConfig:
        self._error_banner.hide()
        prob = self._current_problem()

        modes = []
        if self._chk_seq.isChecked():
            modes.append("Sequential")
        if self._chk_multi.isChecked():
            modes.append("Multi-core")
        if self._chk_dask.isChecked() and DASK_AVAILABLE:
            modes.append("Distributed")
        if not modes:
            raise ValueError("Select at least one execution mode.")

        # Dataset & size
        data_path = None
        if self._rb_preset.isChecked():
            size = self._size_combo.currentData()
        elif self._rb_custom.isChecked():
            if prob == "graph":
                size = (int(self._custom_n_spin.value()), int(self._custom_edges_spin.value()))
            else:
                size = int(self._custom_n_spin.value())
        else:
            data_path = self._file_edit.text().strip()
            if not data_path or not Path(data_path).is_file():
                raise ValueError("Please select an existing dataset file.")
            if self._loaded_size is None and not self._inspect_dataset_file(data_path):
                raise ValueError(self._file_info.text())
            size = self._loaded_size

        # Validate K-Means specific bounds
        k = int(self._km_k_spin.value())
        max_iter = int(self._km_iter_spin.value() if prob == "kmeans" else self._gr_iter_spin.value())
        if prob == "kmeans":
            if isinstance(size, int) and k > size:
                raise ValueError(f"Clusters k ({k}) cannot exceed number of data points ({size}).")
            if data_path:
                arr = km_load_dataset(data_path)
                km_validate_dataset(arr, k)

        # Experiments
        exps = []
        if self._chk_exp_modes.isChecked():
            exps.append("modes")
        if self._chk_exp_workers.isChecked():
            exps.append("workers")
        if self._chk_exp_chunks.isChecked():
            exps.append("chunks")
        if self._chk_exp_all_sizes.isChecked() and self._rb_preset.isChecked():
            if "modes" not in exps:
                exps.insert(0, "modes")
            exps.append("all_sizes")

        worker_list = self._parse_int_list(self._worker_list_edit.text(), "Worker scaling list")
        if "workers" in exps and not worker_list:
            raise ValueError("Worker scaling list cannot be empty when Worker scaling is selected.")
        chunk_list = self._parse_int_list(self._chunk_list_edit.text(), "Chunk scaling list")

        cfg = ExperimentConfig(
            problem=prob,
            size=size,
            modes=tuple(modes),
            workers=int(self._workers_spin.value()),
            chunk_size=int(self._chunk_spin.value()),
            strategy=str(self._strategy_combo.currentData()),
            balance=bool(self._balance_chk.isChecked()),
            repetitions=int(self._reps_spin.value()),
            seed=int(self._seed_spin.value()),
            k=k,
            graph_algorithm=str(self._gr_algo_combo.currentData()),
            data_path=data_path,
            max_iter=max_iter,
            experiments=tuple(exps),
            worker_list=worker_list or (1, 2, 4),
            chunk_list=chunk_list,
            inject_fault=bool(self._chk_inject_fault.isChecked()),
            fault_threshold_pct=int(self._fault_pct_spin.value()),
        )
        cfg.validate()
        return cfg

    def _update_estimate(self) -> None:
        try:
            # Lightweight count without failing if user is mid-typing a file path
            prob = self._current_problem()
            exps = []
            if self._chk_exp_modes.isChecked():
                exps.append("modes")
            if self._chk_exp_workers.isChecked():
                exps.append("workers")
            if self._chk_exp_chunks.isChecked():
                exps.append("chunks")
            if self._chk_exp_all_sizes.isChecked() and self._rb_preset.isChecked():
                if "modes" not in exps:
                    exps.insert(0, "modes")
                exps.append("all_sizes")
            modes = []
            if self._chk_seq.isChecked():
                modes.append("Sequential")
            if self._chk_multi.isChecked():
                modes.append("Multi-core")
            if self._chk_dask.isChecked() and DASK_AVAILABLE:
                modes.append("Distributed")
            if not exps or not modes:
                tl_only = " + 3 timeline scenarios" if self._chk_run_timeline.isChecked() else ""
                self._estimate_label.setText(f"Estimated runs: 0{tl_only}")
                return
            w_list = self._parse_int_list(self._worker_list_edit.text(), "Worker scaling list") or (1, 2, 4)
            c_list = self._parse_int_list(self._chunk_list_edit.text(), "Chunk scaling list")
            cfg = ExperimentConfig(
                problem=prob,
                size=PRESETS[prob]["sizes"][0],
                modes=tuple(modes),
                workers=int(self._workers_spin.value()),
                chunk_size=int(self._chunk_spin.value()),
                repetitions=int(self._reps_spin.value()),
                experiments=tuple(exps),
                worker_list=w_list,
                chunk_list=c_list,
            )
            grids = build_grids(cfg)
            n_runs = sum(len(g) for g in grids.values()) * cfg.repetitions
            extra = " + 3 timeline scenarios" if self._chk_run_timeline.isChecked() else ""
            self._estimate_label.setText(f"Estimated benchmark runs: {n_runs}{extra}")
        except Exception:
            self._estimate_label.setText("Estimated runs: check inputs")

    def _show_error(self, message: str) -> None:
        self._error_label.setText(message)
        self._error_banner.show()

    def _preferred_parallel_backend(self, cfg: ExperimentConfig) -> str:
        if "Multi-core" in cfg.modes:
            return "multicore"
        if "Distributed" in cfg.modes and DASK_AVAILABLE:
            return "dask"
        return "multicore"

    def _on_start(self) -> None:
        try:
            cfg = self.build_config()
            if not cfg.experiments:
                if self._chk_run_timeline.isChecked():
                    self.timeline_requested.emit(cfg, self._preferred_parallel_backend(cfg))
                    return
                raise ValueError("Select at least one benchmark suite (Modes, Workers, Chunks, or Timeline).")
        except Exception as exc:
            self._show_error(str(exc))
            return
        self.start_requested.emit(cfg, self._chk_run_timeline.isChecked())

    def _on_run_timeline(self) -> None:
        try:
            cfg = self.build_config()
        except Exception as exc:
            self._show_error(str(exc))
            return
        self.timeline_requested.emit(cfg, self._preferred_parallel_backend(cfg))

    def set_running(self, running: bool) -> None:
        self._btn_start.setEnabled(not running)
        self._btn_timeline.setEnabled(not running)
        self._btn_stop.setEnabled(running)
