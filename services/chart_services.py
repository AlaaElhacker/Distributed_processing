"""Chart service: builds the four required charts as matplotlib Figures.

No Qt and no pyplot here, so the same figures can be
  * shown in the GUI (FigureCanvasQTAgg),
  * written into the PDF report (ExportService.export_pdf_report),
  * saved as PNG files.

    figs = build_all(result["summary"], timeline_result)    # dict name -> Figure
    fig  = fig_time(summary)                                # or one by one

`summary` is the DataFrame returned by run_experiment()["summary"].
`timeline_result` is the dict returned by run_timeline_comparison().
Every function returns a Figure even when there is no data (a message figure),
so the GUI never has to special-case an empty chart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from backend.scheduler import plot_worker_timeline

CHART_NAMES = {
    "1_execution_time": "Execution time",
    "2_speedup_efficiency": "Speedup & efficiency",
    "3_chunk_size": "Chunk size effect",
    "4_worker_timeline": "Worker timeline",
}

MODE_COLORS = {"Sequential": "#64748b", "Multi-core": "#2563eb", "Distributed": "#f59e0b"}
_MODE_ORDER = ("Sequential", "Multi-core", "Distributed")


def _color(mode):
    return MODE_COLORS.get(mode, "#10b981")


def _ordered_modes(modes):
    present = set(modes)
    return [m for m in _MODE_ORDER if m in present] + sorted(present - set(_MODE_ORDER))


def message_figure(text: str, title: str = "") -> Figure:
    fig = Figure(figsize=(8, 4.5))
    ax = fig.subplots()
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=11, color="#64748b", wrap=True)
    if title:
        ax.set_title(title)
    return fig


def _subset(summary, experiment):
    if summary is None or len(summary) == 0 or "experiment" not in summary:
        return pd.DataFrame()
    return summary[summary["experiment"] == experiment]


def _no_data(title, experiment):
    return message_figure(f"No data yet.\nRun an experiment that includes \"{experiment}\".", title)


def _parallel_workers(s):
    par = s[s["mode"] != "Sequential"]
    return int(par["workers"].max()) if len(par) else 1


# ----------------------------------------------------------------------
# Chart 1: execution time of the three modes
# ----------------------------------------------------------------------
def fig_time(summary) -> Figure:
    s = _subset(summary, "modes")
    if s.empty:
        return _no_data("Execution time of the three modes", "modes")
    sizes = sorted(s["size"].unique())
    labels = [s[s["size"] == z]["size_label"].iloc[0] for z in sizes]
    modes = _ordered_modes(s["mode"])
    fig = Figure(figsize=(8, 4.5))
    ax = fig.subplots()
    wd = 0.8 / len(modes)
    for i, m in enumerate(modes):
        d = (s[s["mode"] == m].groupby("size")[["time_mean", "time_std"]].mean()
             .reindex(sizes))
        ax.bar(np.arange(len(sizes)) + i * wd, d["time_mean"], wd,
               yerr=d["time_std"].fillna(0), capsize=3, label=m, color=_color(m))
    ax.set_xticks(np.arange(len(sizes)) + wd * (len(modes) - 1) / 2)
    ax.set_xticklabels(labels)
    ax.set_yscale("log")
    ax.set_xlabel("Problem size")
    ax.set_ylabel("Execution time (s, log scale)")
    ax.set_title(f"Execution time of the three modes ({_parallel_workers(s)} workers)")
    ax.legend()
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Chart 2: speedup and efficiency against the number of workers
# ----------------------------------------------------------------------
def fig_speedup(summary) -> Figure:
    s = _subset(summary, "workers")
    s = s[s["mode"] != "Sequential"] if len(s) else s
    if s.empty:
        return _no_data("Speedup and efficiency", "workers")
    fig = Figure(figsize=(11, 4.2))
    a1, a2 = fig.subplots(1, 2)
    for m in _ordered_modes(s["mode"]):
        d = s[s["mode"] == m].sort_values("workers")
        a1.plot(d["workers"], d["speedup"], "o-", label=m, color=_color(m))
        a2.plot(d["workers"], d["efficiency"], "o-", label=m, color=_color(m))
    ws = sorted(s["workers"].unique())
    a1.plot(ws, ws, "k--", label="Ideal")
    a2.axhline(1, color="k", ls="--", label="Ideal")
    a1.set(xlabel="Workers", ylabel="Speedup S(n)", title="Speedup")
    a2.set(xlabel="Workers", ylabel="Efficiency E(n)", title="Parallel efficiency")
    for a in (a1, a2):
        a.set_xticks(ws)
        a.legend()
        a.grid(alpha=.3)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Chart 3: effect of chunk size on total execution time
# ----------------------------------------------------------------------
def fig_chunk(summary) -> Figure:
    s = _subset(summary, "chunks")
    if s.empty:
        return _no_data("Effect of chunk size", "chunks")
    fig = Figure(figsize=(8, 4.5))
    ax = fig.subplots()
    par = s[s["mode"] != "Sequential"]
    for m in _ordered_modes(par["mode"]):
        d = par[par["mode"] == m].sort_values("chunk")
        ax.errorbar(d["chunk"], d["time_mean"], yerr=d["time_std"].fillna(0),
                    fmt="o-", capsize=3, label=m, color=_color(m))
    seq = s[s["mode"] == "Sequential"]["time_mean"]
    if len(seq):
        ax.axhline(seq.iloc[0], color="k", ls="--", label="Sequential")
    ax.set_xscale("log")
    ax.set_xlabel("Chunk size")
    ax.set_ylabel("Total time (s)")
    ax.set_title(f"Effect of chunk size ({_parallel_workers(s)} workers)")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Chart 4: worker timeline (which worker ran which task, and when)
# ----------------------------------------------------------------------
def fig_timeline(timeline_result, show_ids=False) -> Figure:
    """timeline_result = {scenario name: {"timeline", "per_worker", "summary"}}.
    All scenarios share one time axis so before/after balancing is comparable."""
    if not timeline_result:
        return message_figure("No data yet.\nPress \"Run timeline comparison\" to create this chart.",
                              "Worker timeline")
    n = len(timeline_result)
    xmax = max(float(r["timeline"]["end"].max()) for r in timeline_result.values())
    fig = Figure(figsize=(11, 2.6 * n + 0.6))
    axes = np.atleast_1d(fig.subplots(n, 1, squeeze=False).ravel())
    for ax, (name, r) in zip(axes, timeline_result.items()):
        s = r["summary"]
        plot_worker_timeline(
            r, f"{name} | makespan {s['makespan_s']:.2f}s, imbalance "
               f"{s['imbalance_ratio']:.2f}, utilization {s['avg_utilization']:.0%}",
            n_workers=len(r["per_worker"]), ax=ax, show_ids=show_ids)
        ax.set_xlim(0, xmax * 1.02)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
def build_all(summary, timeline_result=None) -> dict:
    """The four charts, keyed like CHART_NAMES (ready for export_pdf_report)."""
    return {"1_execution_time": fig_time(summary),
            "2_speedup_efficiency": fig_speedup(summary),
            "3_chunk_size": fig_chunk(summary),
            "4_worker_timeline": fig_timeline(timeline_result)}


def save_all(figures: dict, folder, prefix="", dpi=150) -> list:
    """Save every figure as PNG. Returns the list of paths."""
    from pathlib import Path
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fig in figures.items():
        p = folder / f"{prefix}{name}.png"
        fig.savefig(p, dpi=dpi)
        paths.append(p)
    return paths
