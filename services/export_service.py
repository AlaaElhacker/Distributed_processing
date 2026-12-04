"""Export service: CSV export, PDF report (bonus) and saving history to results/.

No Qt here. Three jobs:

1. CSV export (Results screen "Export" button)
       exp.export_summary_csv(result, "x/summary.csv")
       exp.export_runs_csv(result, "x/runs.csv")
       exp.export_history_csv(history_df, "x/history.csv")
       exp.export_timeline_csv(timeline_result, "x/scheduling")   # 3 files

2. PDF performance report
       exp.export_pdf_report("x/report.pdf", result, figures)
   `figures` is {"name": matplotlib Figure} (the four charts). The charts are
   built elsewhere, so this module does not depend on them.

3. Persistence: every finished job is saved to results/jobs/job_0001/ ...
       exp.save_job(record)        # called by ExperimentService
       exp.load_history()          # called once when the app starts
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from backend.common import machine_info, size_label

_MEASURE_COLS = ["mode", "size_label", "workers", "chunk", "time_mean", "time_std",
                 "speedup", "efficiency", "mem_mb", "cpu_pct", "quality", "iterations"]
_OVERHEAD_COLS = ["experiment", "mode", "workers", "chunk", "time_mean", "startup_s",
                  "overhead_s", "overhead_pct", "mem_mb"]
_META_KEYS = ("id", "kind", "config", "status", "error", "started_at", "finished_at", "resources")


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _fmt(v):
    if v is None or (isinstance(v, float) and v != v):
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


class ExportService:
    def __init__(self, results_dir: str | Path = "results"):
        self.results_dir = Path(results_dir)
        self.jobs_dir = self.results_dir / "jobs"

    # ==================================================================
    # 1. CSV export
    # ==================================================================
    @staticmethod
    def _write_csv(df: pd.DataFrame, path, index=False) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=index, encoding="utf-8")
        return path

    def export_runs_csv(self, result: dict, path) -> Path:
        """Every single run (all repetitions)."""
        return self._write_csv(result["runs"], path)

    def export_summary_csv(self, result: dict, path) -> Path:
        """Averages per configuration (time, speedup, efficiency, memory, ...)."""
        return self._write_csv(result["summary"], path)

    def export_history_csv(self, history: pd.DataFrame, path) -> Path:
        return self._write_csv(history, path)

    def export_timeline_csv(self, timeline_result: dict, prefix) -> list[Path]:
        """timeline_result = {scenario name: {"timeline", "per_worker", "summary"}}.
        Writes <prefix>_summary.csv, <prefix>_timeline.csv, <prefix>_workers.csv."""
        prefix = str(prefix)
        summary = pd.DataFrame([{"scenario": name, **pkg["summary"]}
                                for name, pkg in timeline_result.items()])
        timeline = pd.concat([pkg["timeline"].assign(scenario=name)
                              for name, pkg in timeline_result.items()], ignore_index=True)
        workers = pd.concat([pkg["per_worker"].rename_axis("worker_id").reset_index()
                             .assign(scenario=name) for name, pkg in timeline_result.items()],
                            ignore_index=True)
        return [self._write_csv(summary, f"{prefix}_summary.csv"),
                self._write_csv(timeline, f"{prefix}_timeline.csv"),
                self._write_csv(workers, f"{prefix}_workers.csv")]

    # ==================================================================
    # 2. PDF performance report
    # ==================================================================
    def export_pdf_report(self, path, result: dict, figures: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = result.get("config", {})
        summary = result["summary"]

        cover = [f"Problem: {cfg.get('problem', '-')}",
                 f"Size: {size_label(cfg['size']) if 'size' in cfg else '-'}",
                 f"Modes: {', '.join(cfg.get('modes', []))}",
                 f"Workers: {cfg.get('workers', '-')}   Chunk size: {cfg.get('chunk_size', '-')}",
                 f"Scheduling: {cfg.get('strategy', '-')}"
                 + (" + LPT" if cfg.get("balance") else ""),
                 f"Repetitions per run: {cfg.get('repetitions', '-')}   Seed: {cfg.get('seed', '-')}",
                 f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
                 "",
                 "Experimental setup:"]
        cover += [f"   {k}: {v}" for k, v in machine_info().items()]

        with PdfPages(path) as pdf:
            self._text_page(pdf, "Performance Report", cover)
            for fig in (figures or {}).values():
                pdf.savefig(fig)
            for exp in summary["experiment"].unique():
                part = summary[summary["experiment"] == exp]
                cols = [c for c in _MEASURE_COLS if c in part.columns]
                self._table_page(pdf, f"Measurements - {exp}", part[cols])
            ovh = summary[summary["mode"] != "Sequential"]
            cols = [c for c in _OVERHEAD_COLS if c in ovh.columns]
            self._table_page(pdf, "Communication overhead estimate", ovh[cols])
        return path

    @staticmethod
    def _text_page(pdf, title, lines):
        fig = Figure(figsize=(8.3, 11.7))
        fig.text(.08, .93, title, fontsize=20, weight="bold")
        for i, line in enumerate(lines):
            fig.text(.08, .86 - i * .035, line, fontsize=11)
        pdf.savefig(fig)

    @staticmethod
    def _table_page(pdf, title, df, rows_per_page=22):
        if df.empty:
            return
        d = df.astype(object).apply(lambda col: col.map(_fmt))
        for i in range(0, len(d), rows_per_page):
            fig = Figure(figsize=(11.7, 8.3))
            ax = fig.subplots()
            ax.axis("off")
            ax.set_title(f"{title} ({i // rows_per_page + 1})", loc="left", fontsize=13)
            part = d.iloc[i:i + rows_per_page]
            table = ax.table(cellText=part.values, colLabels=part.columns,
                             loc="upper center", cellLoc="center")
            table.auto_set_font_size(False)
            table.set_fontsize(7)
            table.scale(1, 1.4)
            pdf.savefig(fig)

    # ==================================================================
    # 3. Persistence (results/jobs/job_0001/...)
    # ==================================================================
    def _job_dir(self, job_id: int) -> Path:
        return self.jobs_dir / f"job_{int(job_id):04d}"

    def save_job(self, record: dict) -> Path:
        """Save one finished job. meta.json is written last: a folder without it
        means the save was interrupted and it is ignored on load."""
        folder = self._job_dir(record["id"])
        folder.mkdir(parents=True, exist_ok=True)
        meta = {k: record.get(k) for k in _META_KEYS}
        result = record.get("result")

        if result is not None and record["kind"] == "experiment":
            self._write_csv(result["runs"], folder / "runs.csv")
            self._write_csv(result["summary"], folder / "summary.csv")
        elif result is not None and record["kind"] == "timeline":
            meta["scenarios"] = list(result)
            for i, pkg in enumerate(result.values()):
                self._write_csv(pkg["timeline"], folder / f"scenario_{i}_timeline.csv")
                self._write_csv(pkg["per_worker"], folder / f"scenario_{i}_workers.csv", index=True)
                with open(folder / f"scenario_{i}_summary.json", "w", encoding="utf-8") as f:
                    json.dump(pkg["summary"], f, default=_json_default)

        with open(folder / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=_json_default)
        return folder

    def load_history(self) -> list[dict]:
        """All saved jobs, oldest first. Broken/incomplete folders are skipped."""
        records = []
        if not self.jobs_dir.exists():
            return records
        for folder in sorted(self.jobs_dir.glob("job_*")):
            try:
                records.append(self._load_job(folder))
            except Exception:
                continue
        return sorted(records, key=lambda r: r["id"])

    def _load_job(self, folder: Path) -> dict:
        with open(folder / "meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        cfg = meta["config"]
        if isinstance(cfg.get("size"), list):            # JSON turns (nodes, edges) into a list
            cfg["size"] = tuple(cfg["size"])

        result = None
        if meta["kind"] == "experiment" and (folder / "summary.csv").exists():
            result = {"runs": pd.read_csv(folder / "runs.csv"),
                      "summary": pd.read_csv(folder / "summary.csv"),
                      "config": cfg}
        elif meta["kind"] == "timeline" and meta.get("scenarios"):
            result = {}
            for i, name in enumerate(meta["scenarios"]):
                with open(folder / f"scenario_{i}_summary.json", encoding="utf-8") as f:
                    summ = json.load(f)
                result[name] = {"result": None,
                                "timeline": pd.read_csv(folder / f"scenario_{i}_timeline.csv"),
                                "per_worker": pd.read_csv(folder / f"scenario_{i}_workers.csv",
                                                          index_col=0),
                                "summary": summ}

        return dict(id=meta["id"], kind=meta["kind"], config=cfg, status=meta["status"],
                    error=meta.get("error") or "", started_at=meta["started_at"],
                    finished_at=meta["finished_at"], result=result,
                    resources=meta.get("resources") or {})