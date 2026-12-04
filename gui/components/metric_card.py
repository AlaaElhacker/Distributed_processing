"""Reusable metric cards for Monitor and Results screens."""
from __future__ import annotations

from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout


class MetricCard(QFrame):
    """Dark card displaying a label, prominent metric value, and optional subtitle."""

    def __init__(self, title: str, value: str = "-", subtitle: str = "",
                 accent: str | None = None, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(3)

        self._title = QLabel(title.upper())
        self._title.setObjectName("StatTitle")

        self._value = QLabel(str(value))
        self._value.setObjectName("StatValue")
        if accent:
            self._value.setStyleSheet(f"color: {accent};")

        self._sub = QLabel(subtitle)
        self._sub.setObjectName("StatSub")
        self._sub.setVisible(bool(subtitle))

        lay.addWidget(self._title)
        lay.addWidget(self._value)
        lay.addWidget(self._sub)

    def set_value(self, value) -> None:
        text = str(value)
        if self._value.text() != text:
            self._value.setText(text)

    def set_subtitle(self, subtitle: str) -> None:
        if self._sub.text() != subtitle:
            self._sub.setText(subtitle)
        self._sub.setVisible(bool(subtitle))

    def set_color(self, color: str | None) -> None:
        self._value.setStyleSheet(f"color: {color};" if color else "")


# Alias so existing imports of StatCard continue to work cleanly
StatCard = MetricCard
