"""Sidebar navigation component with branding, screen tabs, status badge, and host info."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QButtonGroup, QFrame, QLabel, QPushButton, QVBoxLayout, QWidget

from backend.common import DASK_AVAILABLE, machine_info
from gui.styles.theme import state_badge_style


class Sidebar(QFrame):
    """Persistent left navigation rail."""

    page_selected = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(238)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 20, 16, 16)
        lay.setSpacing(6)

        title = QLabel("Parallel Compute")
        title.setObjectName("AppTitle")
        subtitle = QLabel("Distributed Performance Studio")
        subtitle.setObjectName("AppSubtitle")
        lay.addWidget(title)
        lay.addWidget(subtitle)
        lay.addSpacing(18)

        sec = QLabel("WORKSPACE")
        sec.setObjectName("SidebarSection")
        lay.addWidget(sec)
        lay.addSpacing(4)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: list[QPushButton] = []

        nav_items = [
            "1. Configure & Run",
            "2. Live Monitor",
            "3. Results & Analysis",
        ]
        for idx, text in enumerate(nav_items):
            btn = QPushButton(text)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            if idx == 0:
                btn.setChecked(True)
            btn.clicked.connect(lambda _checked=False, i=idx: self.page_selected.emit(i))
            self._group.addButton(btn, idx)
            self._buttons.append(btn)
            lay.addWidget(btn)

        lay.addStretch(1)

        # Live status card in sidebar footer
        status_box = QFrame()
        status_box.setObjectName("SubCard")
        s_lay = QVBoxLayout(status_box)
        s_lay.setContentsMargins(12, 10, 12, 10)
        s_lay.setSpacing(6)

        s_hdr = QLabel("ENGINE STATUS")
        s_hdr.setObjectName("SidebarSection")
        self._state_badge = QLabel("IDLE")
        self._state_badge.setStyleSheet(state_badge_style("idle"))
        self._state_detail = QLabel("Ready to run experiments")
        self._state_detail.setObjectName("SidebarStatus")
        self._state_detail.setWordWrap(True)

        s_lay.addWidget(s_hdr)
        s_lay.addWidget(self._state_badge)
        s_lay.addWidget(self._state_detail)
        lay.addWidget(status_box)

        lay.addSpacing(6)

        # Host environment footer
        info = machine_info()
        dask_ver = info.get("Dask", "not installed") if DASK_AVAILABLE else "unavailable"
        env_label = QLabel(
            f"CPU: {info['Logical cores']} logical ({info['Physical cores']} phys)\n"
            f"RAM: {info['RAM (GB)']} GB  |  Dask: {dask_ver}"
        )
        env_label.setObjectName("AppSubtitle")
        env_label.setWordWrap(True)
        lay.addWidget(env_label)

    def set_active_index(self, idx: int) -> None:
        if 0 <= idx < len(self._buttons):
            self._buttons[idx].setChecked(True)

    def update_status(self, state: str, detail: str = "") -> None:
        self._state_badge.setText(state.upper())
        self._state_badge.setStyleSheet(state_badge_style(state))
        if detail:
            self._state_detail.setText(detail)
        elif state == "idle":
            self._state_detail.setText("Ready to run experiments")
