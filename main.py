"""Application entry point for the Distributed Processing desktop GUI."""
from __future__ import annotations

import multiprocessing as mp
import os
import sys

os.environ.setdefault("QT_API", "pyside6")

from PySide6.QtWidgets import QApplication

from gui.main_window import MainWindow
from gui.styles.theme import apply_theme


def create_application(argv: list[str] | None = None, results_dir: str = "results") -> tuple[QApplication, MainWindow]:
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Distributed Processing Performance Studio")
    apply_theme(app)
    window = MainWindow(results_dir=results_dir)
    return app, window


def main() -> int:
    mp.freeze_support()
    app, window = create_application()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
