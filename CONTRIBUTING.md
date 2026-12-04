# Contributing

Thank you for contributing to **DistributedProcessing**!

## Development Setup

1. Clone the repository and create a Python 3.9+ virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```
2. Install runtime and development/testing dependencies:
   ```bash
   pip install -r requirements-dev.txt
   ```

## Architecture Guidelines

- Keep responsibilities strictly separated across `GUI → Services → Backend`:
  - `backend/` must remain pure Python/NumPy/Dask with no Qt imports.
  - `services/` manages orchestration, monitoring, chart figure creation, and exports without Qt dependencies.
  - `gui/` handles presentation and user interaction only; run heavy jobs in background threads via `ExperimentService`.
- Keep file paths cross-platform using `pathlib.Path` and `encoding="utf-8"`.
- Ensure multiprocessing entry points stay guarded by `if __name__ == "__main__":` for Windows/macOS `spawn` compatibility.

## Running Tests Before Submitting a PR

```bash
python -m pytest -v
python -m pytest tests/testkemeans.py -v
```

> **Note:** Dask Distributed tests bind local TCP ports on `127.0.0.1` (`LocalCluster`). Run tests in an environment that permits localhost networking.

## Pull Request Checklist

- All existing and new tests pass.
- No generated outputs (`results/`), virtual environments (`.venv/`), or secrets (`.env`) are staged.
- Documentation (`README.md`) is updated if configuration options or dependencies change.
