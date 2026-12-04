"""Dark theme tokens, QSS loader, and matplotlib dark-mode adapter."""
from __future__ import annotations

from pathlib import Path

from matplotlib.colors import to_hex

PRIMARY = "#3b82f6"
PRIMARY_DARK = "#2563eb"
ACCENT = "#06b6d4"
DANGER = "#ef4444"
DANGER_DARK = "#dc2626"
SUCCESS = "#10b981"
WARNING = "#f59e0b"

BG = "#0b101b"
SURFACE = "#111827"
SURFACE_ALT = "#0f1623"
BORDER = "#1e293b"
BORDER_STRONG = "#263248"
TEXT = "#e2e8f0"
TEXT_BRIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"

SIDEBAR_BG = "#080c15"
SIDEBAR_TEXT = "#94a3b8"
SIDEBAR_ACTIVE = "#131c2e"

STATE_COLORS = {
    "idle": "#64748b",
    "running": PRIMARY,
    "stopping": WARNING,
    "finished": SUCCESS,
    "cancelled": WARNING,
    "error": DANGER,
}

_QSS_PATH = Path(__file__).with_name("theme.qss")


def load_qss() -> str:
    return _QSS_PATH.read_text(encoding="utf-8")


def apply_theme(app) -> None:
    """Apply the dark scientific computing theme to QApplication."""
    app.setStyle("Fusion")
    app.setStyleSheet(load_qss())


def state_badge_style(state: str) -> str:
    """Inline pill badge style for a ProgressTracker state."""
    color = STATE_COLORS.get(state, "#64748b")
    return (
        f"background-color: {color}; color: #ffffff; border-radius: 10px; "
        f"padding: 3px 12px; font-weight: 700; font-size: 11px;"
    )


def _is_dark_color(c) -> bool:
    try:
        hx = to_hex(c)
    except Exception:
        return False
    r, g, b = int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)
    return (0.299 * r + 0.587 * g + 0.114 * b) < 90


def style_figure_dark(fig) -> None:
    """Adapt a matplotlib Figure (e.g. from chart_services) to the dark GUI theme
    without modifying chart_services.py or affecting PDF export figures."""
    if fig is None:
        return
    fig.patch.set_facecolor(SURFACE)
    fig.patch.set_edgecolor(SURFACE)

    for ax in fig.get_axes():
        ax.set_facecolor(SURFACE_ALT)
        ax.title.set_color(TEXT_BRIGHT)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.tick_params(colors=TEXT_MUTED, which="both")
        for spine in ax.spines.values():
            spine.set_color(BORDER_STRONG)
        for axis in (ax.xaxis, ax.yaxis):
            for gl in axis.get_gridlines():
                gl.set_color("#263248")
                gl.set_alpha(0.55)

        # Remap black / very dark lines (such as "k--" Ideal / Sequential baselines)
        for line in ax.get_lines():
            if _is_dark_color(line.get_color()):
                line.set_color("#cbd5e1")

        for txt in ax.texts:
            if _is_dark_color(txt.get_color()):
                txt.set_color(TEXT_MUTED)

        leg = ax.get_legend()
        if leg is not None:
            frame = leg.get_frame()
            frame.set_facecolor("#162032")
            frame.set_edgecolor(BORDER_STRONG)
            for t in leg.get_texts():
                t.set_color(TEXT)
