"""Reusable widgets shared across screens: headers, cards, ChartView, DataFrameTable."""
from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHeaderView, QLabel, QSizePolicy,
                               QTableView, QVBoxLayout, QWidget)
from shiboken6 import isValid

from gui.components.metric_card import MetricCard, StatCard
from gui.styles.theme import style_figure_dark


def page_header(title: str, subtitle: str = "") -> QWidget:
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(3)
    t = QLabel(title)
    t.setObjectName("PageTitle")
    lay.addWidget(t)
    if subtitle:
        s = QLabel(subtitle)
        s.setObjectName("PageSubtitle")
        s.setWordWrap(True)
        lay.addWidget(s)
    return box


def card(layout=None, object_name: str = "Card") -> QFrame:
    """Styled dark card container."""
    frame = QFrame()
    frame.setObjectName(object_name)
    if layout is not None:
        frame.setLayout(layout)
    return frame


class SafeFigureCanvas(FigureCanvasQTAgg):
    """FigureCanvasQTAgg guarded against late Qt singleShot _draw_idle after C++ deletion."""

    def _draw_idle(self):
        if not isValid(self):
            return
        try:
            super()._draw_idle()
        except RuntimeError:
            pass


class ChartView(QWidget):
    """Embeds a matplotlib Figure in Qt and adapts it to the dark dashboard theme."""

    def __init__(self, with_toolbar: bool = True, dark_mode: bool = True, parent=None):
        super().__init__(parent)
        self._with_toolbar = with_toolbar
        self._dark_mode = dark_mode
        self._figure = Figure(figsize=(8, 4.5))
        if self._dark_mode:
            style_figure_dark(self._figure)
        self._canvas = SafeFigureCanvas(self._figure)
        self._canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._toolbar: NavigationToolbar2QT | None = None
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)
        self.setMinimumHeight(280)
        if self._with_toolbar:
            self._toolbar = NavigationToolbar2QT(self._canvas, self)
            self._toolbar.setStyleSheet(
                "QToolBar { background: #0f1623; border: 1px solid #1e293b; border-radius: 6px; padding: 2px; }"
                "QToolButton { background: transparent; border-radius: 4px; padding: 3px; }"
                "QToolButton:hover { background: #1e293b; }"
            )
            self._layout.addWidget(self._toolbar)
        self._layout.addWidget(self._canvas, 1)

    @property
    def figure(self):
        return self._figure

    def set_figure(self, fig) -> None:
        if fig is None:
            return
        if self._dark_mode:
            style_figure_dark(fig)
        self._figure = fig
        fig.set_canvas(self._canvas)
        self._canvas.figure = fig
        w_px, h_px = self._canvas.get_width_height()
        if w_px > 0 and h_px > 0:
            fig.set_size_inches(w_px / fig.dpi, h_px / fig.dpi, forward=False)
        if self._toolbar is not None:
            self._toolbar.update()
        self._canvas.draw_idle()

    def save_png(self, path, dpi: int = 150) -> None:
        if self._figure is not None:
            self._figure.savefig(path, dpi=dpi, facecolor=self._figure.get_facecolor())

    def closeEvent(self, event) -> None:
        self._canvas._draw_pending = False
        super().closeEvent(event)


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


class DataFrameModel(QAbstractTableModel):
    def __init__(self, df: pd.DataFrame | None = None, parent=None):
        super().__init__(parent)
        self._df = df if df is not None else pd.DataFrame()

    def set_frame(self, df: pd.DataFrame) -> None:
        self.beginResetModel()
        self._df = df if df is not None else pd.DataFrame()
        self.endResetModel()

    @property
    def frame(self) -> pd.DataFrame:
        return self._df

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._df)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._df.columns)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.DisplayRole:
            return _fmt(self._df.iat[index.row(), index.column()])
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignCenter)
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return str(self._df.columns[section])
        return str(section + 1)


class DataFrameTable(QTableView):
    """Read-only table for pandas DataFrames (history, summaries, raw runs)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._model = DataFrameModel()
        self.setModel(self._model)
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setStretchLastSection(True)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)

    def set_frame(self, df: pd.DataFrame) -> None:
        keep = self.selected_row()
        self._model.set_frame(df)
        if 0 <= keep < len(df):
            self.selectRow(keep)

    def selected_row(self) -> int:
        rows = self.selectionModel().selectedRows() if self.selectionModel() else []
        return rows[0].row() if rows else -1

    def frame(self) -> pd.DataFrame:
        return self._model.frame


__all__ = ["page_header", "card", "MetricCard", "StatCard", "SafeFigureCanvas", "ChartView", "DataFrameModel", "DataFrameTable"]
